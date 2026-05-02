from __future__ import annotations

import asyncio
import math
import pickle
import re
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import CrossEncoder, SentenceTransformer

REPO_ROOT = Path(__file__).resolve().parents[1]
CHROMA_PATH = REPO_ROOT / "code" / ".chromadb"
COLLECTION_NAME = "supportcorpus"
COMPANIES = ("hackerrank", "claude", "visa")


def _embedding_model() -> SentenceTransformer:
    if not hasattr(_embedding_model, "_model"):
        _embedding_model._model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model._model


def _reranker() -> CrossEncoder:
    if not hasattr(_reranker, "_model"):
        _reranker._model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker._model


def _collection():
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_collection(COLLECTION_NAME)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def _bm25_path(company: str) -> Path:
    return REPO_ROOT / "code" / f".bm25_{company}.pkl"


def _load_bm25_bundle(company: str) -> dict[str, Any]:
    path = _bm25_path(company)
    if not path.exists():
        return {"records": [], "tokenized_corpus": [], "bm25": None}
    with path.open("rb") as handle:
        return pickle.load(handle)


def _semantic_results(query: str, company: str) -> tuple[list[dict[str, Any]], float]:
    collection = _collection()
    embedding = _embedding_model().encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
    result = collection.query(
        query_embeddings=[embedding.tolist()],
        n_results=12,
        where={"company": company},
        include=["documents", "metadatas", "distances"],
    )
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    items = []
    top_similarity = 0.0
    for document, metadata, distance in zip(documents, metadatas, distances):
        similarity = max(0.0, 1.0 - float(distance))
        top_similarity = max(top_similarity, similarity)
        items.append(
            {
                "text": document,
                "sourcefile": metadata.get("sourcefile", ""),
                "company": metadata.get("company", company),
                "title": metadata.get("title", ""),
                "chunkhash": metadata.get("chunkhash", ""),
                "semantic_score": similarity,
                "keyword_score": 0.0,
            }
        )
    return items, top_similarity


def _keyword_results(query: str, company: str) -> tuple[list[dict[str, Any]], float]:
    bundle = _load_bm25_bundle(company)
    bm25 = bundle.get("bm25")
    records = bundle.get("records", [])
    if not bm25 or not records:
        return [], 0.0

    scores = bm25.get_scores(_tokenize(query))
    max_score = max((float(score) for score in scores), default=0.0)
    top_indexes = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)[:12]
    ranked = []
    for idx in top_indexes:
        record = records[idx]
        ranked.append(
            {
                "text": record["text"],
                "sourcefile": record["sourcefile"],
                "company": record["company"],
                "title": record.get("title", ""),
                "chunkhash": record["chunkhash"],
                "semantic_score": 0.0,
                "keyword_score": float(scores[idx]),
            }
        )
    return ranked, max_score


def _confidence_tier(best_final: float, best_semantic: float, support_count: int) -> str:
    if best_final >= 0.74 and (best_semantic >= 0.42 or support_count >= 2):
        return "high"
    if best_final >= 0.50 and (best_semantic >= 0.22 or support_count >= 1):
        return "medium"
    if best_final >= 0.46 and best_semantic >= 0.32:
        return "medium"
    return "low"


def _score_company(query: str, company: str, topk: int) -> dict[str, Any]:
    semantic_hits, top_similarity = _semantic_results(query, company)
    keyword_hits, max_keyword_score = _keyword_results(query, company)
    merged: dict[str, dict[str, Any]] = {}

    for hit in semantic_hits + keyword_hits:
        chunkhash = hit["chunkhash"]
        existing = merged.get(chunkhash)
        if existing:
            existing["semantic_score"] = max(existing["semantic_score"], hit["semantic_score"])
            existing["keyword_score"] = max(existing["keyword_score"], hit["keyword_score"])
            existing["in_both"] = existing["semantic_score"] > 0 and existing["keyword_score"] > 0
        else:
            merged[chunkhash] = {
                **hit,
                "in_both": hit["semantic_score"] > 0 and hit["keyword_score"] > 0,
            }

    candidates = sorted(
        merged.values(),
        key=lambda item: max(item["semantic_score"], item["keyword_score"]),
        reverse=True,
    )[:18]
    if not candidates:
        return {
            "company": company,
            "results": [],
            "confidencetier": "low",
            "best_score": 0.0,
            "best_semantic": 0.0,
            "support_count": 0,
        }

    rerank_pairs = [(query, candidate["text"]) for candidate in candidates]
    rerank_scores = _reranker().predict(rerank_pairs)

    for candidate, rerank_score in zip(candidates, rerank_scores):
        keyword_norm = (
            min(1.0, candidate["keyword_score"] / max_keyword_score)
            if max_keyword_score > 0
            else 0.0
        )
        rerank_norm = _sigmoid(float(rerank_score))
        bonus = 0.05 if candidate["in_both"] else 0.0
        final_score = (
            0.40 * candidate["semantic_score"]
            + 0.20 * keyword_norm
            + 0.40 * rerank_norm
            + bonus
        )
        candidate["keyword_norm"] = keyword_norm
        candidate["rerank_score"] = float(rerank_score)
        candidate["rerank_norm"] = rerank_norm
        candidate["score"] = min(1.0, final_score)

    ranked = sorted(candidates, key=lambda item: item["score"], reverse=True)
    support_count = sum(1 for item in ranked[:3] if item["score"] >= 0.58)
    best_score = ranked[0]["score"]
    best_semantic = ranked[0]["semantic_score"]
    confidence = _confidence_tier(best_score, best_semantic, support_count)

    return {
        "company": company,
        "results": [
            {
                "text": item["text"],
                "sourcefile": item["sourcefile"],
                "company": item["company"],
                "score": item["score"],
                "semantic_score": item["semantic_score"],
                "keyword_score": item["keyword_score"],
                "keyword_norm": item["keyword_norm"],
                "rerank_score": item["rerank_score"],
                "rerank_norm": item["rerank_norm"],
                "confidencetier": confidence,
                "chunkhash": item["chunkhash"],
            }
            for item in ranked[:topk]
        ],
        "confidencetier": confidence,
        "best_score": best_score,
        "best_semantic": max(top_similarity, best_semantic),
        "support_count": support_count,
    }


def _score_best_company(query: str, topk: int) -> dict[str, Any]:
    candidates = [_score_company(query, current_company, topk) for current_company in COMPANIES]
    return max(
        candidates,
        key=lambda item: (
            item["best_score"],
            item["support_count"],
            item["best_semantic"],
        ),
    )


async def retrieve_detailed(query: str, company: str, topk: int = 5) -> dict[str, Any]:
    if company in COMPANIES:
        return _score_company(query, company, topk)

    return _score_best_company(query, topk)


async def retrieve(query: str, company: str, topk: int = 5) -> list[dict[str, Any]]:
    detailed = await retrieve_detailed(query, company, topk=topk)
    return detailed["results"]
