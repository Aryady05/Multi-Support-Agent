from __future__ import annotations

import asyncio
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering

from llmclient import callllm

REPO_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = REPO_ROOT / "support_tickets" / "support_tickets.csv"
OUTPUT_PATH = REPO_ROOT / "code" / "dedupmap.json"
LOG_PATH = REPO_ROOT / "code" / "agent.log"
SIMILARITY_THRESHOLD = 0.85

logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
LOGGER = logging.getLogger(__name__)


def _embedding_model() -> SentenceTransformer:
    if not hasattr(_embedding_model, "_model"):
        _embedding_model._model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model._model


def _ticket_text(row: pd.Series) -> str:
    subject = str(row.get("Subject", "") or "").strip()
    issue = str(row.get("Issue", "") or "").strip()
    company = str(row.get("Company", "") or "").strip()
    return f"Company: {company}\nSubject: {subject}\nIssue: {issue}".strip()


def _cluster_labels(embeddings) -> list[int]:
    clustering_kwargs: dict[str, Any] = {
        "n_clusters": None,
        "distance_threshold": 1.0 - SIMILARITY_THRESHOLD,
        "linkage": "average",
    }
    try:
        model = AgglomerativeClustering(metric="cosine", **clustering_kwargs)
    except TypeError:
        model = AgglomerativeClustering(affinity="cosine", **clustering_kwargs)
    return model.fit_predict(embeddings).tolist()


async def _theme_for_cluster(rows: list[str]) -> str:
    prompt = (
        "Name the shared surge topic across these support tickets in 3-7 words. "
        "Reply with only the topic title.\n\n"
        + "\n\n".join(rows[:5])
    )
    try:
        response, _ = await callllm(
            prompt=prompt,
            system="You summarize duplicate support surges into concise themes.",
        )
        return response.strip().splitlines()[0][:80] or "Untitled surge"
    except Exception as error:
        LOGGER.warning("Unable to label duplicate cluster: %s", error)
        return "Untitled surge"


async def run_deduplication() -> dict[str, Any]:
    dataframe = pd.read_csv(INPUT_PATH).fillna("")
    if dataframe.empty:
        OUTPUT_PATH.write_text("{}", encoding="utf-8")
        return {"map": {}, "surge_topics": []}

    texts = [_ticket_text(row) for _, row in dataframe.iterrows()]
    embeddings = _embedding_model().encode(texts, normalize_embeddings=True, show_progress_bar=False)
    labels = _cluster_labels(embeddings)

    clusters: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        clusters[label].append(index)

    dedup_map: dict[str, dict[str, Any]] = {}
    surge_topics: list[dict[str, Any]] = []

    for members in clusters.values():
        canonical = min(members)
        for member in sorted(members):
            if member == canonical:
                dedup_map[str(member)] = {"process": True}
            else:
                dedup_map[str(member)] = {"process": False, "copyfrom": canonical}

        if len(members) >= 3:
            theme = await _theme_for_cluster([texts[idx] for idx in members])
            surge_topics.append(
                {
                    "theme": theme,
                    "size": len(members),
                    "members": members,
                }
            )

    OUTPUT_PATH.write_text(json.dumps(dedup_map, indent=2), encoding="utf-8")

    if surge_topics:
        print("Surge report:")
        for item in surge_topics:
            print(f"- {item['theme']} ({item['size']} tickets)")
    else:
        print("Surge report: none detected")

    return {"map": dedup_map, "surge_topics": surge_topics}


def main() -> None:
    asyncio.run(run_deduplication())


if __name__ == "__main__":
    main()
