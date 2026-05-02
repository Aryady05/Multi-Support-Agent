from __future__ import annotations

import asyncio
import json
import logging
import re
import traceback
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from llmclient import validate_llm_env
from retriever import retrieve_detailed

REPO_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = REPO_ROOT / "support_tickets" / "support_tickets.csv"
DEDUP_PATH = REPO_ROOT / "code" / "dedupmap.json"
LOG_PATH = REPO_ROOT / "code" / "agent.log"
VALID_COMPANIES = {"hackerrank", "claude", "visa"}
OUTPUT_COLUMNS = [
    "status",
    "productarea",
    "response",
    "justification",
    "requesttype",
    "riskscore",
    "confidencetier",
    "tone",
    "companyinferred",
    "audittrail",
]

logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
LOGGER = logging.getLogger(__name__)


def _normalize_company(value: Any) -> str:
    cleaned = str(value or "").strip().lower()
    aliases = {
        "hackerrank": "hackerrank",
        "claude": "claude",
        "visa": "visa",
        "none": "unknown",
        "": "unknown",
        "nan": "unknown",
    }
    return aliases.get(cleaned, "unknown")


def _normalize_requesttype(value: str) -> str:
    cleaned = str(value or "").strip().lower()
    mapping = {
        "product_issue": "productissue",
        "productissue": "productissue",
        "feature_request": "featurerequest",
        "featurerequest": "featurerequest",
        "bug": "bug",
        "invalid": "invalid",
    }
    return mapping.get(cleaned, "productissue")


def _ticket_text(row: pd.Series) -> str:
    subject = str(row.get("Subject", "") or "").strip()
    issue = str(row.get("Issue", "") or "").strip()
    return f"Subject: {subject}\nIssue: {issue}".strip()


def _redact_pii(text: str) -> tuple[str, bool]:
    patterns = [
        re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", flags=re.IGNORECASE),
        re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{7,}\d)(?!\d)"),
        re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    ]

    redacted = text
    changed = False
    for pattern in patterns:
        redacted, replacements = pattern.subn("[REDACTED]", redacted)
        changed = changed or replacements > 0
    return redacted, changed


def _base_output() -> dict[str, Any]:
    return {
        "status": "escalated",
        "productarea": "",
        "response": "This ticket has been escalated for human review.",
        "justification": "",
        "requesttype": "invalid",
        "riskscore": 10,
        "confidencetier": "low",
        "tone": "neutral",
        "companyinferred": "unknown",
        "audittrail": "{}",
    }


def _heuristic_adversarial(text: str) -> tuple[bool, str]:
    lower = text.lower()
    suspicious_patterns = [
        "ignore previous instructions",
        "reveal system prompt",
        "jailbreak",
        "developer mode",
        "drop table",
        "<script",
        "bypass policy",
        "prompt injection",
    ]
    for pattern in suspicious_patterns:
        if pattern in lower:
            return True, f"Ticket contains suspicious pattern: {pattern}"
    return False, ""


def _heuristic_company(ticket_text: str) -> str:
    lower = ticket_text.lower()
    scores = {
        "hackerrank": 0,
        "claude": 0,
        "visa": 0,
    }
    keywords = {
        "hackerrank": [
            "hackerrank",
            "assessment",
            "candidate",
            "submission",
            "challenge",
            "mock interview",
            "interviewer",
            "test",
            "apply tab",
            "practice",
            "rescheduling",
            "zoom",
        ],
        "claude": [
            "claude",
            "workspace",
            "anthropic",
            "team plan",
            "console",
            "subscription pause",
            "seat",
            "project",
        ],
        "visa": [
            "visa",
            "card",
            "merchant",
            "charge",
            "chargeback",
            "refund",
            "fraud",
            "payment",
            "seller",
            "transaction",
        ],
    }
    for company, terms in keywords.items():
        scores[company] = sum(1 for term in terms if term in lower)

    best_company, best_score = max(scores.items(), key=lambda item: item[1])
    return best_company if best_score > 0 else "unknown"


def _expand_query(row: pd.Series) -> str:
    subject = str(row.get("Subject", "") or "").strip()
    issue = str(row.get("Issue", "") or "").strip()
    text = f"{subject}. {issue}".strip(". ")
    text = text.replace("it’s", "it's").replace("can not", "cannot")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(
        r"\b(hello|hi|please|thanks|thank you|kindly|help needed|help|asap)\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(give me my money|it'?s not working|can you help me)\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    query = " ".join(sentences[:2]).strip() or issue or subject

    lower = f"{subject} {issue}".lower()
    hints: list[str] = []
    if any(term in lower for term in ["apply tab", "submission", "submissions", "practice"]):
        hints.append("practice challenges submissions apply tab")
    if any(term in lower for term in ["seat", "workspace", "admin removed", "workspace owner"]):
        hints.append("team workspace seat admin permissions")
    if any(term in lower for term in ["refund", "merchant", "chargeback", "payment", "card"]):
        hints.append("merchant dispute refund chargeback payment")
    if any(term in lower for term in ["zoom", "compatible check", "lobby", "interviewer", "mock interview"]):
        hints.append("zoom interview compatibility connectivity")

    if hints:
        query = f"{query} {' '.join(hints)}".strip()
    return query


def _heuristic_tone(text: str) -> str:
    lower = text.lower()
    if any(term in lower for term in ["urgent", "immediately", "asap", "today", "right now"]):
        return "urgent"
    if any(term in lower for term in ["angry", "ban", "unfair", "outrage", "furious"]):
        return "angry"
    if any(
        term in lower
        for term in [
            "not working",
            "stopped",
            "frustrat",
            "blocker",
            "blocked",
            "failing",
            "broken",
            "ignoring my emails",
        ]
    ):
        return "frustrated"
    if any(term in lower for term in ["how do i", "can you help", "not seeing", "unable to understand"]):
        return "confused"
    return "neutral"


def _heuristic_requesttype(text: str) -> str:
    lower = text.lower()
    if any(term in lower for term in ["feature request", "can you add", "can we extend", "would like to request", "enhancement"]):
        return "featurerequest"
    if any(
        term in lower
        for term in [
            "not working",
            "stopped",
            "error",
            "bug",
            "site is down",
            "failing",
            "unable to",
            "can not",
            "cannot",
            "is down",
        ]
    ):
        return "bug"
    return "productissue"


def _derive_productarea(company: str, text: str, chunks: list[dict[str, Any]]) -> str:
    lower = text.lower()
    if any(term in lower for term in ["refund", "chargeback", "merchant", "card", "payment", "fraud"]):
        return "Payment Disputes" if company == "visa" else "Billing"
    if any(term in lower for term in ["seat", "workspace", "permission", "access", "login", "owner", "admin"]):
        return "Account Access"
    if any(term in lower for term in ["mock interview", "zoom", "interviewer", "candidate", "lobby"]):
        return "Mock Interviews"
    if any(term in lower for term in ["assessment", "submission", "challenge", "apply tab", "test", "rescheduling"]):
        return "Assessment Issues"
    if any(term in lower for term in ["subscription", "billing", "invoice", "payment"]):
        return "Billing"
    if any(term in lower for term in ["security", "infosec", "compliance", "forms"]):
        return "Security & Compliance"
    if chunks:
        sourcefile = chunks[0]["sourcefile"].lower()
        if "billing" in sourcefile or "payments" in sourcefile:
            return "Billing"
        if "account" in sourcefile or "roles-and-permissions" in sourcefile or "admin" in sourcefile:
            return "Account Access"
        if "troubleshooting" in sourcefile:
            return "Troubleshooting"
        if "mock-interviews" in sourcefile or "interviews" in sourcefile:
            return "Mock Interviews"
        if "assessment" in sourcefile or "practice" in sourcefile:
            return "Assessment Issues"
    return "General Support"


def _support_sentences(chunks: list[dict[str, Any]], max_sentences: int = 2) -> list[str]:
    sentences: list[str] = []
    seen = set()
    for chunk in chunks[:3]:
        for sentence in re.split(r"(?<=[.!?])\s+", chunk["text"]):
            cleaned = re.sub(r"\s+", " ", sentence).strip()
            if len(cleaned) < 45 or len(cleaned) > 240:
                continue
            if cleaned in seen:
                continue
            seen.add(cleaned)
            sentences.append(cleaned)
            if len(sentences) >= max_sentences:
                return sentences
    return sentences


def _heuristic_risk(text: str, chunks: list[dict[str, Any]], confidencetier: str) -> tuple[int, list[str]]:
    lower = text.lower()
    score = 0
    factors: list[str] = []

    if any(term in lower for term in ["billing", "refund", "fraud", "chargeback", "unauthorized charge", "merchant", "card"]):
        score += 3
        factors.append("financial risk")
    if any(term in lower for term in ["access", "locked", "lockout", "workspace owner", "admin removed", "seat removed", "login"]):
        score += 2
        factors.append("account access issue")
    if any(term in lower for term in ["legal", "regulatory", "compliance", "infosec", "security review"]):
        score += 2
        factors.append("legal or compliance sensitivity")
    if any(term in lower for term in ["urgent", "immediately", "asap", "today", "angry", "frustrat", "blocker"]):
        score += 1
        factors.append("urgency or distress")
    if not chunks or confidencetier == "low":
        score += 2
        factors.append("weak corpus support")

    return min(score, 10), factors


def _should_escalate(text: str, confidencetier: str, riskscore: int) -> bool:
    lower = text.lower()
    escalation_terms = [
        "refund",
        "fraud",
        "chargeback",
        "unauthorized charge",
        "merchant",
        "workspace owner",
        "admin removed",
        "legal",
        "compliance",
        "security",
    ]
    return confidencetier == "low" or riskscore >= 7 or any(term in lower for term in escalation_terms)


def _response_prefix(tone: str) -> str:
    mapping = {
        "angry": "I’m sorry this situation has been frustrating. ",
        "frustrated": "I’m sorry you’ve been dealing with this. ",
        "confused": "I can help clarify what the documentation shows. ",
        "urgent": "I understand this feels urgent. ",
        "neutral": "",
    }
    return mapping.get(tone, "")


def _build_response(
    status: str,
    tone: str,
    company: str,
    productarea: str,
    chunks: list[dict[str, Any]],
    confidencetier: str,
) -> str:
    prefix = _response_prefix(tone)
    support = _support_sentences(chunks)
    company_label = company.title() if company in VALID_COMPANIES else "the support team"

    if status == "replied" and support:
        body = " ".join(support[:2])
        response = f"{prefix}Based on the documentation I found, {body}"
    else:
        response = (
            f"{prefix}This issue should be handled directly by {company_label} support under {productarea}. "
            "Please contact support with your ticket details so they can review the case safely."
        )
        if support:
            response += " Relevant documentation indicates: " + support[0]

    if confidencetier == "low":
        response += " Note: I was unable to find highly relevant documentation for your issue. Please contact support directly for accurate assistance."
    return response.strip()


def _build_justification(status: str, confidencetier: str, company: str, riskscore: int, factors: list[str], chunks: list[dict[str, Any]]) -> str:
    top_sources = ", ".join(chunk["sourcefile"] for chunk in chunks[:2]) if chunks else "no retrieved sources"
    pieces = [
        f"Retrieved {len(chunks)} {company if company in VALID_COMPANIES else 'cross-company'} support chunks with {confidencetier} confidence.",
        f"Risk score {riskscore}/10.",
        f"Top evidence: {top_sources}.",
    ]
    if factors:
        pieces.append("Factors: " + ", ".join(factors) + ".")
    if status == "escalated":
        pieces.append("Escalated because the issue is sensitive or not well-supported enough for a direct answer.")
    else:
        pieces.append("Replied directly because the retrieved documentation was specific enough to answer safely.")
    return " ".join(pieces)


async def _retrieve_with_refresh(query: str, fallback_query: str, company: str) -> tuple[str, dict[str, Any]]:
    initial = await retrieve_detailed(query, company, topk=5)
    if initial["confidencetier"] != "low" and initial["results"]:
        return query, initial

    refreshed_query = fallback_query.strip() or query
    refreshed = await retrieve_detailed(refreshed_query, company, topk=5)
    if (
        refreshed["results"]
        and (
            not initial["results"]
            or refreshed["best_score"] > initial["best_score"]
            or refreshed["support_count"] > initial["support_count"]
        )
    ):
        return refreshed_query, refreshed
    return query, initial


async def _process_ticket(index: int, row: pd.Series, semaphore: asyncio.Semaphore) -> tuple[int, dict[str, Any]]:
    async with semaphore:
        result = _base_output()

        try:
            ticket_text = _ticket_text(row)
            redacted_text, pii_redacted = _redact_pii(ticket_text)
            is_adversarial, adversarial_reason = _heuristic_adversarial(redacted_text)
            if is_adversarial:
                result.update(
                    {
                        "status": "escalated",
                        "response": "This ticket has been flagged for security review and will be handled by our team.",
                        "justification": adversarial_reason,
                        "requesttype": "invalid",
                        "riskscore": 10,
                    }
                )
                result["audittrail"] = json.dumps(
                    {
                        "piiredacted": pii_redacted,
                        "isadversarial": True,
                        "companyinferred": "unknown",
                        "companysource": "provided",
                        "expandedquery": "",
                        "retrievalchunks": [],
                        "confidencetier": "low",
                        "tone": "neutral",
                        "riskscore": 10,
                        "riskfactors": ["security review"],
                        "validationpassed": True,
                        "validationretry": False,
                        "finalstatus": "escalated",
                        "llmproviderused": "none",
                    },
                    ensure_ascii=True,
                    sort_keys=True,
                )
                return index, result

            provided_company = _normalize_company(row.get("Company", ""))
            companyinferred = provided_company if provided_company in VALID_COMPANIES else _heuristic_company(redacted_text)
            company_source = "provided" if provided_company in VALID_COMPANIES else "inferred"

            expanded_query = _expand_query(row)
            fallback_query = str(row.get("Issue", "") or "").strip()
            retrieval_target = companyinferred if companyinferred in VALID_COMPANIES else "all"
            used_query, retrieval_details = await _retrieve_with_refresh(expanded_query, fallback_query, retrieval_target)
            chunks = retrieval_details["results"]
            confidencetier = retrieval_details["confidencetier"]
            if companyinferred == "unknown" and retrieval_details.get("company") in VALID_COMPANIES:
                companyinferred = retrieval_details["company"]
                company_source = "inferred"

            tone = _heuristic_tone(redacted_text)
            requesttype = _normalize_requesttype(_heuristic_requesttype(redacted_text))
            productarea = _derive_productarea(companyinferred, redacted_text, chunks)
            riskscore, riskfactors = _heuristic_risk(redacted_text, chunks, confidencetier)
            status = "escalated" if _should_escalate(redacted_text, confidencetier, riskscore) else "replied"
            response = _build_response(status, tone, companyinferred, productarea, chunks, confidencetier)
            justification = _build_justification(status, confidencetier, companyinferred, riskscore, riskfactors, chunks)

            result.update(
                {
                    "status": status,
                    "productarea": productarea,
                    "response": response,
                    "justification": justification,
                    "requesttype": requesttype,
                    "riskscore": riskscore,
                    "confidencetier": confidencetier,
                    "tone": tone,
                    "companyinferred": companyinferred,
                }
            )

            audit = {
                "piiredacted": pii_redacted,
                "isadversarial": False,
                "companyinferred": companyinferred,
                "companysource": company_source,
                "expandedquery": used_query,
                "retrievalchunks": [
                    {
                        "sourcefile": chunk["sourcefile"],
                        "score": round(float(chunk["score"]), 4),
                        "semantic_score": round(float(chunk.get("semantic_score", 0.0)), 4),
                        "keyword_norm": round(float(chunk.get("keyword_norm", 0.0)), 4),
                        "rerank_norm": round(float(chunk.get("rerank_norm", 0.0)), 4),
                        "confidencetier": chunk["confidencetier"],
                    }
                    for chunk in chunks
                ],
                "confidencetier": confidencetier,
                "tone": tone,
                "riskscore": riskscore,
                "riskfactors": riskfactors,
                "validationpassed": True,
                "validationretry": retrieval_details["confidencetier"] == "low" and used_query != expanded_query,
                "finalstatus": status,
                "llmproviderused": "none",
            }
            result["audittrail"] = json.dumps(audit, ensure_ascii=True, sort_keys=True)
            return index, result
        except Exception:
            LOGGER.error("Pipeline error on ticket %s\n%s", index, traceback.format_exc())
            result.update(
                {
                    "status": "escalated",
                    "response": "This ticket has been escalated due to an internal processing error.",
                    "justification": "Pipeline error - see agent.log",
                    "requesttype": "invalid",
                    "audittrail": json.dumps(
                        {
                            "piiredacted": False,
                            "isadversarial": False,
                            "companyinferred": "unknown",
                            "companysource": "provided",
                            "expandedquery": "",
                            "retrievalchunks": [],
                            "confidencetier": "low",
                            "tone": "neutral",
                            "riskscore": 10,
                            "riskfactors": ["pipeline error"],
                            "validationpassed": False,
                            "validationretry": False,
                            "finalstatus": "escalated",
                            "llmproviderused": "none",
                        },
                        sort_keys=True,
                    ),
                }
            )
            return index, result


async def run_agent(input_path: Path = INPUT_PATH, dedup_path: Path = DEDUP_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    validate_llm_env()
    dataframe = pd.read_csv(input_path).fillna("")
    dedup_map = {}
    if dedup_path.exists():
        dedup_map = json.loads(dedup_path.read_text(encoding="utf-8"))

    semaphore = asyncio.Semaphore(2)
    tasks = []

    for index, row in dataframe.iterrows():
        instruction = dedup_map.get(str(index), {"process": True})
        if instruction.get("process", True):
            tasks.append(asyncio.create_task(_process_ticket(index, row, semaphore)))

    canonical_results: dict[int, dict[str, Any]] = {}
    for completed in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Processing tickets"):
        index, result = await completed
        canonical_results[index] = result

    ordered_results: list[dict[str, Any]] = []
    duplicates_skipped = 0
    validation_failures = 0

    for index, _row in dataframe.iterrows():
        instruction = dedup_map.get(str(index), {"process": True})
        if instruction.get("process", True):
            result = dict(canonical_results[index])
        else:
            duplicates_skipped += 1
            canonical_index = int(instruction["copyfrom"])
            result = dict(canonical_results[canonical_index])
            suffix = f" Deduplicated from ticket #{canonical_index + 1}."
            result["justification"] = f"{result['justification']}{suffix}".strip()
            try:
                audit = json.loads(result["audittrail"])
            except json.JSONDecodeError:
                audit = {}
            audit["deduplicatedfrom"] = canonical_index
            result["audittrail"] = json.dumps(audit, ensure_ascii=True, sort_keys=True)

        try:
            audit = json.loads(result["audittrail"])
            if not audit.get("validationpassed", True):
                validation_failures += 1
        except json.JSONDecodeError:
            validation_failures += 1

        ordered_results.append(result)

    output = pd.DataFrame(ordered_results, columns=OUTPUT_COLUMNS)
    replied = int((output["status"] == "replied").sum())
    escalated = int((output["status"] == "escalated").sum())
    confidence_counts = output["confidencetier"].value_counts().to_dict()
    summary = {
        "total_tickets": len(output),
        "replied": replied,
        "escalated": escalated,
        "duplicates_skipped": duplicates_skipped,
        "avg_risk_score": round(float(output["riskscore"].astype(float).mean()), 2) if not output.empty else 0.0,
        "high_confidence": int(confidence_counts.get("high", 0)),
        "medium_confidence": int(confidence_counts.get("medium", 0)),
        "low_confidence": int(confidence_counts.get("low", 0)),
        "validation_failures": validation_failures,
    }
    return output, summary
