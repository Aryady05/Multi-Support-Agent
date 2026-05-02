from __future__ import annotations

import hashlib
import html
import json
import pickle
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CHROMA_PATH = REPO_ROOT / "code" / ".chromadb"
COLLECTION_NAME = "supportcorpus"
COMPANIES = ("hackerrank", "claude", "visa")
SUPPORTED_EXTENSIONS = {".md", ".txt", ".html", ".json"}
SKIP_FILENAMES = {"index.md"}
CHUNK_SIZE = 220
CHUNK_OVERLAP = 40


def _embedding_model() -> SentenceTransformer:
    if not hasattr(_embedding_model, "_model"):
        _embedding_model._model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model._model


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def _clean_markdown(text: str) -> str:
    text = re.sub(r"^---\n.*?\n---\n", " ", text, flags=re.DOTALL)
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"`{1,3}", " ", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*_>-]", " ", text)
    text = re.sub(r"^\s*Last updated:.*$", " ", text, flags=re.MULTILINE | re.IGNORECASE)
    text = re.sub(r"^\s*_Last updated:.*_$", " ", text, flags=re.MULTILINE | re.IGNORECASE)
    return html.unescape(text)


def _clean_html(text: str) -> str:
    text = re.sub(r"<script.*?</script>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    return html.unescape(text)


def _json_to_text(payload: Any) -> str:
    if isinstance(payload, dict):
        return "\n".join(f"{key}: {_json_to_text(value)}" for key, value in payload.items())
    if isinstance(payload, list):
        return "\n".join(_json_to_text(item) for item in payload)
    return str(payload)


def _extract_title(raw_text: str, path: Path) -> str:
    frontmatter_title = re.search(r'^title:\s*"?(.*?)"?\s*$', raw_text, flags=re.MULTILINE)
    if frontmatter_title:
        return frontmatter_title.group(1).strip()

    heading = re.search(r"^#\s+(.+)$", raw_text, flags=re.MULTILINE)
    if heading:
        return heading.group(1).strip()

    return path.stem


def _read_document(path: Path) -> tuple[str, str]:
    raw_text = path.read_text(encoding="utf-8", errors="ignore")
    title = _extract_title(raw_text, path)
    suffix = path.suffix.lower()

    if suffix == ".json":
        try:
            payload = json.loads(raw_text)
            body = _json_to_text(payload)
        except json.JSONDecodeError:
            body = raw_text
    elif suffix == ".html":
        body = _clean_html(raw_text)
    else:
        body = _clean_markdown(raw_text)

    body = re.sub(r"\r\n?", "\n", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    body = re.sub(r"[ \t]+", " ", body)
    return title, body.strip()


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _collection():
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _existing_chunk_hashes(collection) -> set[str]:
    existing = collection.get(include=["metadatas"])
    hashes = set()
    for metadata in existing.get("metadatas", []):
        if metadata and metadata.get("chunkhash"):
            hashes.add(metadata["chunkhash"])
    return hashes


def _upsert_batch(collection, company: str, records: list[dict[str, str]]) -> int:
    if not records:
        return 0

    embeddings = _embedding_model().encode(
        [record["text"] for record in records],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    ids = [record["chunkhash"] for record in records]
    documents = [record["text"] for record in records]
    metadatas = [
        {
            "company": company,
            "sourcefile": record["sourcefile"],
            "title": record["title"],
            "chunkhash": record["chunkhash"],
        }
        for record in records
    ]
    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings.tolist(),
    )
    return len(records)


def _bm25_path(company: str) -> Path:
    return REPO_ROOT / "code" / f".bm25_{company}.pkl"


def _build_bm25_indexes(collection) -> dict[str, int]:
    counts: dict[str, int] = {}
    for company in COMPANIES:
        fetched = collection.get(
            where={"company": company},
            include=["documents", "metadatas"],
        )
        documents = fetched.get("documents", [])
        metadatas = fetched.get("metadatas", [])
        records = []
        tokenized = []
        for document, metadata in zip(documents, metadatas):
            if not document or not metadata:
                continue
            records.append(
                {
                    "text": document,
                    "sourcefile": metadata.get("sourcefile", ""),
                    "company": metadata.get("company", company),
                    "title": metadata.get("title", ""),
                    "chunkhash": metadata.get("chunkhash", ""),
                }
            )
            tokenized.append(_tokenize(document))

        bundle = {
            "records": records,
            "tokenized_corpus": tokenized,
            "bm25": BM25Okapi(tokenized) if tokenized else None,
        }
        with _bm25_path(company).open("wb") as handle:
            pickle.dump(bundle, handle)
        counts[company] = len(records)
    return counts


def build_index() -> dict[str, Any]:
    collection = _collection()
    existing_hashes = _existing_chunk_hashes(collection)
    pending_by_company: dict[str, list[dict[str, str]]] = defaultdict(list)
    inserted_counts = {company: 0 for company in COMPANIES}
    total_files = 0

    for company in COMPANIES:
        for path in sorted((DATA_ROOT / company).rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            if path.name.lower() in SKIP_FILENAMES:
                continue
            total_files += 1
            title, text = _read_document(path)
            relative_path = path.relative_to(REPO_ROOT).as_posix()
            for chunk in _chunk_text(text):
                chunkhash = hashlib.md5(chunk.encode("utf-8")).hexdigest()
                if chunkhash in existing_hashes:
                    continue
                existing_hashes.add(chunkhash)
                pending_by_company[company].append(
                    {
                        "text": chunk,
                        "sourcefile": relative_path,
                        "title": title,
                        "chunkhash": chunkhash,
                    }
                )

        inserted_counts[company] = _upsert_batch(collection, company, pending_by_company[company])

    bm25_counts = _build_bm25_indexes(collection)
    summary = {
        "total_files": total_files,
        "indexed_chunks": inserted_counts,
        "bm25_chunks": bm25_counts,
    }
    print(f"Total files read: {total_files}")
    for company in COMPANIES:
        print(
            f"{company}: indexed {inserted_counts[company]} new chunks, "
            f"BM25 corpus {bm25_counts[company]} chunks"
        )
    return summary


def main() -> None:
    build_index()


if __name__ == "__main__":
    main()
