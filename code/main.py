from __future__ import annotations

import argparse
import asyncio
import json
import shutil
from pathlib import Path

import pandas as pd

import dedup
import indexer
from agent import run_agent
from llmclient import get_call_stats, validate_llm_env

REPO_ROOT = Path(__file__).resolve().parents[1]
CHROMA_PATH = REPO_ROOT / "code" / ".chromadb"
OUTPUT_PATH = REPO_ROOT / "support_tickets" / "output.csv"
EVALUABLE_OUTPUT_PATH = REPO_ROOT / "support_tickets" / "output_evaluable.csv"


def _reset_indexes() -> None:
    if CHROMA_PATH.exists():
        shutil.rmtree(CHROMA_PATH)
    for path in (REPO_ROOT / "code").glob(".bm25_*.pkl"):
        path.unlink()


def _should_index(reindex: bool) -> bool:
    return reindex or not CHROMA_PATH.exists() or not any(CHROMA_PATH.iterdir())


def _build_evaluable_output(rich_output: pd.DataFrame) -> pd.DataFrame:
    inputs = pd.read_csv(REPO_ROOT / "support_tickets" / "support_tickets.csv").fillna("")
    evaluable = pd.DataFrame(
        {
            "issue": inputs["Issue"],
            "subject": inputs["Subject"],
            "company": inputs["Company"],
            "response": rich_output["response"],
            "product_area": rich_output["productarea"],
            "status": rich_output["status"],
            "request_type": rich_output["requesttype"].replace(
                {
                    "productissue": "product_issue",
                    "featurerequest": "feature_request",
                }
            ),
            "justification": rich_output["justification"],
        }
    )
    return evaluable


async def _async_main(reindex: bool) -> None:
    try:
        validate_llm_env()
    except RuntimeError as error:
        print(f"Cannot run agent pipeline: {error}")
        print("Add GROQAPIKEY and GEMINIAPIKEY to your environment or repo-root .env, then rerun.")
        return

    if reindex:
        _reset_indexes()

    if _should_index(reindex):
        indexer.build_index()
    else:
        print("Skipping indexing because code/.chromadb already exists.")

    dedup_result = await dedup.run_deduplication()
    output, summary = await run_agent()
    output.to_csv(OUTPUT_PATH, index=False)
    evaluable = _build_evaluable_output(output)
    evaluable.to_csv(EVALUABLE_OUTPUT_PATH, index=False)

    call_stats = get_call_stats()
    print("============ AGENT SUMMARY ============")
    print(f"Total tickets          : {summary['total_tickets']}")
    print(f"Replied                : {summary['replied']}")
    print(f"Escalated              : {summary['escalated']}")
    print(f"Duplicates skipped     : {summary['duplicates_skipped']}")
    print(f"Surge topics detected  : {len(dedup_result['surge_topics'])}")
    print(f"Avg risk score         : {summary['avg_risk_score']:.1f}")
    print(f"High confidence        : {summary['high_confidence']}")
    print(f"Medium confidence      : {summary['medium_confidence']}")
    print(f"Low confidence         : {summary['low_confidence']}")
    print(f"Validation failures    : {summary['validation_failures']}")
    print(f"Groq calls             : {call_stats.get('groq', 0)}")
    print(f"Gemini fallback calls  : {call_stats.get('gemini', 0)}")
    print(f"Output written to      : {OUTPUT_PATH.relative_to(REPO_ROOT).as_posix()}")
    print("=======================================")

    summary_path = REPO_ROOT / "code" / "last_run_summary.json"
    summary_payload = {
        **summary,
        "surge_topics_detected": len(dedup_result["surge_topics"]),
        "groq_calls": call_stats.get("groq", 0),
        "gemini_calls": call_stats.get("gemini", 0),
        "output_path": OUTPUT_PATH.relative_to(REPO_ROOT).as_posix(),
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the support triage pipeline.")
    parser.add_argument("--reindex", action="store_true", help="Force a fresh ChromaDB and BM25 rebuild.")
    args = parser.parse_args()
    asyncio.run(_async_main(reindex=args.reindex))


if __name__ == "__main__":
    main()
