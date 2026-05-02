from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[1]
RANDOMSEED = 42
GROQMODEL = "llama-3.3-70b-versatile"
GEMINIMODEL = "models/gemini-2.5-flash"
CALLCOUNTS = {"groq": 0, "gemini": 0}
GROQ_DISABLED = False

random.seed(RANDOMSEED)


def _load_local_env() -> None:
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_local_env()


def _strip_markdown_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def parse_json_response(text: str, fallback: dict[str, Any]) -> dict[str, Any]:
    cleaned = _strip_markdown_fences(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", cleaned, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
    LOGGER.warning("Falling back after JSON parse failure: %s", cleaned[:200])
    return fallback


def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def missing_llm_env_vars() -> list[str]:
    _load_local_env()
    required = ("GROQAPIKEY", "GEMINIAPIKEY")
    return [name for name in required if not os.getenv(name, "").strip()]


def validate_llm_env() -> None:
    missing = missing_llm_env_vars()
    if missing:
        raise RuntimeError(
            "Missing required environment variables: " + ", ".join(missing)
        )


def _get_groq_client():
    from groq import AsyncGroq

    return AsyncGroq(api_key=_require_env("GROQAPIKEY"))


def _build_gemini_model():
    import google.generativeai as genai

    genai.configure(api_key=_require_env("GEMINIAPIKEY"))
    return genai.GenerativeModel(GEMINIMODEL)


async def _call_gemini(full_prompt: str) -> str:
    model = _build_gemini_model()
    generation_config: dict[str, Any] = {
        "temperature": 0.0,
        "top_p": 1,
        "top_k": 1,
        "candidate_count": 1,
        "seed": RANDOMSEED,
    }

    def _generate() -> Any:
        try:
            return model.generate_content(full_prompt, generation_config=generation_config)
        except Exception as error:
            if "seed" not in str(error).lower():
                raise
            fallback_config = dict(generation_config)
            fallback_config.pop("seed", None)
            LOGGER.warning("Gemini SDK does not accept seed; retrying without it.")
            return model.generate_content(full_prompt, generation_config=fallback_config)

    response = await asyncio.to_thread(_generate)
    text = getattr(response, "text", "") or ""
    if not text and getattr(response, "candidates", None):
        parts = []
        for candidate in response.candidates:
            content = getattr(candidate, "content", None)
            for part in getattr(content, "parts", []) or []:
                chunk = getattr(part, "text", "")
                if chunk:
                    parts.append(chunk)
        text = "\n".join(parts)
    if not text:
        raise RuntimeError("Gemini returned an empty response.")
    return text


async def callllm(prompt: str, system: str = "", retries: int = 3) -> tuple[str, str]:
    """
    Returns (response_text, provider_used).
    Tries Groq first with exponential backoff, then falls back to Gemini.
    """

    global GROQ_DISABLED

    for attempt in range(retries):
        full_prompt = f"{system}\n\n{prompt}" if system else prompt
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        try:
            if not GROQ_DISABLED:
                groq_client = _get_groq_client()
                response = await groq_client.chat.completions.create(
                    model=GROQMODEL,
                    messages=messages,
                    temperature=0.0,
                    seed=RANDOMSEED,
                )
                content = response.choices[0].message.content or ""
                CALLCOUNTS["groq"] += 1
                return content, "groq"
        except Exception as groq_error:
            if "rate limit" in str(groq_error).lower():
                GROQ_DISABLED = True
                LOGGER.warning("Groq disabled for the rest of this run after rate-limit exhaustion.")
            LOGGER.warning(
                "Groq attempt %s failed: %s. Falling back to Gemini.",
                attempt + 1,
                groq_error,
            )

        try:
            content = await _call_gemini(full_prompt)
            CALLCOUNTS["gemini"] += 1
            return content, "gemini"
        except Exception as gemini_error:
            LOGGER.warning(
                "Gemini attempt %s failed: %s",
                attempt + 1,
                gemini_error,
            )
            if attempt < retries - 1:
                await asyncio.sleep(2**attempt)

    raise RuntimeError("Both Groq and Gemini failed after all retries.")


def get_call_stats() -> dict[str, int]:
    return dict(CALLCOUNTS)
