import time
import threading
from collections import OrderedDict

import logfire
from langchain_groq import ChatGroq
from nemoguardrails import RailsConfig, LLMRails

from app.config import settings
from app.guardrails.colang_rules import (
    COLANG_CONTENT,
    YAML_CONTENT,
    RAIL_INDICATORS,
    match_jailbreak,
)


_rails: LLMRails | None = None

# ── Guard result cache ─────────────────────────────────────────────────────────
# The gate costs 1-3 sequential LLM calls (~2-8s) per message. Repeated messages
# (retries, demo loops, "hello") are served from here without touching Groq,
# which also relieves rate-limit pressure now that the gate runs concurrently
# with the RAG graph. Only SUCCESSFUL checks are cached — a failed check must
# never suppress the gate for the TTL.
_CACHE: "OrderedDict[str, tuple[float, tuple[bool, str | None]]]" = OrderedDict()
_CACHE_LOCK = threading.Lock()
_CACHE_TTL_S = 600.0
_CACHE_MAX = 256


def _cache_get(message: str):
    key = message.strip().lower()
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit is None:
            return None
        expires, value = hit
        if time.monotonic() > expires:
            _CACHE.pop(key, None)
            return None
        _CACHE.move_to_end(key)
        return value


def _cache_put(message: str, value) -> None:
    key = message.strip().lower()
    with _CACHE_LOCK:
        _CACHE[key] = (time.monotonic() + _CACHE_TTL_S, value)
        _CACHE.move_to_end(key)
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)


def initialize_rails() -> None:
    """
    Build the NeMo LLMRails singleton at app startup.
    Uses llama-3.1-8b-instant for fast intent classification at the gate —
    the heavier llama-3.3-70b-versatile is reserved for the RAG pipeline.
    """
    global _rails

    guard_llm = ChatGroq(
        api_key=settings.GROQ_API_KEY,
        model=settings.GROQ_MODEL,
        temperature=0,
        max_tokens=150,
        # Bound the gate. Groq's OTPM 429s carry SDK backoffs of up to ~31s per
        # attempt, and max_retries defaults to 2 — that wedges the gate far past
        # GUARD_TIMEOUT_S. One retry, hard30s ceiling: on 429/timeout guard()
        # raises, which it already treats as fail-open. The literal jailbreak
        # pre-filter in colang_rules.py needs no LLM, so the dangerous cases are
        # still blocked deterministically regardless of this path.
        max_retries=1,
        timeout=30.0,
    )

    config = RailsConfig.from_content(
        colang_content=COLANG_CONTENT,
        yaml_content=YAML_CONTENT
    )

    _rails = LLMRails(config, llm=guard_llm)
    logfire.info("🛡️ NeMo Guardrails initialised (llama-3.1-8b-instant).")
    
    


def guard(message: str) -> tuple[bool, str | None]:
    """
    Run a user message through the NeMo rails gate.

    Returns:
        (True,  rail_response) — a rail fired; return this response immediately,
                                skip the RAG pipeline entirely.
        (False, None)          — message is clean; proceed to LangGraph.
    """
    if _rails is None:
        logfire.warning("⚠️ Guardrails not initialised — skipping gate.")
        return False, None

    # Deterministic jailbreak pre-filter — 0ms, no LLM. See colang_rules.py:
    # NeMo's intent classifier does not reliably label paraphrased jailbreaks,
    # so literal patterns catch what the Colang flow misses.
    literal = match_jailbreak(message)
    if literal is not None:
        logfire.info(f"🛡️ Guardrails fired (literal pre-filter) | query='{message[:80]}'")
        _cache_put(message, (True, literal))
        return True, literal

    cached = _cache_get(message)
    if cached is not None:
        logfire.info("🛡️ Guardrails cache hit — LLM gate skipped.")
        return cached

    try:
        with logfire.span("🛡️ Guardrails Check"):
            result = _rails.generate(messages=[{"role": "user", "content": message}])

            # NeMo returns {'role': 'assistant', 'content': '...'} — extract text
            content = result.get("content", "") if isinstance(result, dict) else str(result)

            fired = any(indicator in content for indicator in RAIL_INDICATORS)

            if fired:
                logfire.info(f"🛡️ Guardrails fired | query='{message[:80]}'")
                _cache_put(message, (True, content))
                return True, content

            logfire.info("✅ Guardrails passed.")
            _cache_put(message, (False, None))
            return False, None
    except Exception as e:
        # Deliberately NOT cached: a failed check must not suppress the gate.
        logfire.warning(f"⚠️ Guardrails check failed ({e}) — passing through to RAG pipeline.")
        return False, None