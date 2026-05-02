# Support Triage Agent

This project builds a terminal-first Python support triage agent that reads support tickets, deduplicates near-identical requests, retrieves evidence from the local HackerRank, Claude, and Visa corpus with a hybrid semantic plus BM25 retriever, and then runs a guarded multi-stage LLM pipeline to classify risk, generate grounded responses, validate them against the retrieved context, and write structured triage results to CSV.

## Setup

Install dependencies from the repo root:

```bash
pip install -r code/requirements.txt
```

## Environment Variables

Set these in your shell environment or in the repo-root `.env` file:

- `GROQAPIKEY`
- `GEMINIAPIKEY`

## How To Run

Run the full pipeline:

```bash
python code/main.py
```

Force a clean re-index before processing:

```bash
python code/main.py --reindex
```

## Modules

- `llmclient.py`: Unified Groq-first, Gemini-fallback async client. All LLM calls go through this file, which also loads `.env`, tracks provider counts, strips markdown fences, and parses JSON safely.
- `indexer.py`: Reads the local corpus under `data/`, extracts text from supported file types, chunks documents, stores embeddings in ChromaDB, and writes per-company BM25 pickles.
- `retriever.py`: Executes hybrid retrieval by combining Chroma semantic search, BM25 keyword search, deduplication, and cross-encoder reranking before returning grounded context with a confidence tier.
- `dedup.py`: Embeds incoming tickets, clusters near-duplicates, writes `code/dedupmap.json`, and names larger duplicate surges with the shared LLM client.
- `agent.py`: Runs the async ticket pipeline, including PII redaction, adversarial screening, company inference, query expansion, retrieval, tone detection, risk scoring, response generation, validation, and audit trail construction.
- `main.py`: Orchestrates indexing, deduplication, ticket processing, CSV export, and terminal summary reporting.
- `requirements.txt`: Python dependency list for the full local pipeline.

## Design Decisions

- Hybrid retrieval: Chroma semantic search and BM25 complement each other so the agent can find both paraphrased guidance and exact keyword-heavy support articles.
- Two-pass validation: A validator LLM checks whether the drafted response stays grounded in the retrieved context, and a failed first pass triggers one constrained regeneration before final escalation.
- Groq plus Gemini fallback: Groq is used as the primary low-latency model path, while Gemini acts as a second provider to keep the agent resilient during transient provider failures.
- Deterministic seeding: The pipeline uses fixed seeds and zero temperature wherever supported so reruns stay as stable as the underlying model APIs allow.

## Outputs

- `support_tickets/output.csv`: Rich triage output with the extended columns requested for this build.
- `support_tickets/output_evaluable.csv`: A compatibility export that mirrors the starter repo's evaluator-friendly schema.
- `code/dedupmap.json`: Deduplication map used to skip repeated work.
- `code/last_run_summary.json`: Summary snapshot from the most recent run.
