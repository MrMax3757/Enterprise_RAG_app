# ============================================================
# CRITICAL: logfire MUST be configured before ALL other imports
# so that spans from all modules are captured from the start.
# ============================================================
import sys

# Windows consoles default to cp1252, which cannot encode the emoji used in
# logs/spans — that raised UnicodeEncodeError inside logfire's span exporter
# (silently dropping traces) AND inside the error handler below (turning a
# handled exception into a 500). Force UTF-8 before anything prints.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import logfire
import os
import nest_asyncio
import time
import threading
import concurrent.futures
from dotenv import load_dotenv
from opentelemetry import context as otel_context

nest_asyncio.apply()
load_dotenv()
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"), send_to_logfire="if-token-present")

# Now safe to import app modules - logfire is already active
from fastapi import FastAPI, Response
from app.agents.graph import rag_agent
from app.guardrails import initialize_rails, guard
from app.guardrails.colang_rules import match_jailbreak

from pydantic import BaseModel
from typing import Optional


# Initialize FastAPI
app = FastAPI(title="Enterprise Agentic RAG API")

# Hard ceiling on how long a response may wait for the guardrails gate. Normal
# gate latency is 2-8s; this only bites when the gate wedges (LLM outage or a
# rate-limit storm), and it fails OPEN to match guard()'s exception behaviour.
GUARD_TIMEOUT_S = 20.0

# Module-level gate pool — deliberately NOT created per request.
#
# A per-request pool was shut down in the endpoint's `finally:` block with
# `wait=True`. In Python, `finally` runs BEFORE the return value reaches the
# client, so that join blocked the response until a wedged gate thread
# finished — the exact hang GUARD_TIMEOUT_S exists to prevent (observed: the
# "failing open" log printed, then the request never returned).
#
# A shared pool needs no per-request shutdown, so the response is never held
# hostage by gate cleanup. Workers are bounded; a gate that outlives its
# timeout is abandoned (its thread returns the result to a future nobody
# reads) rather than allowed to pile up unboundedly.
_GUARD_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=4, thread_name_prefix="guardrails"
)

# Graph pool — same no-per-request-executor rationale as _GUARD_POOL, but
# separate so a burst of long-running graphs can never delay the safety gate.
# The graph runs here (not inline in the endpoint) so the endpoint can read
# the gate's verdict WHILE the graph is still in flight and return the moment
# guardrails fire — previously a 0ms block still paid the full graph latency
# for an answer that was discarded (observed: 12.7s to return a jailbreak
# refusal).
_GRAPH_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=8, thread_name_prefix="graph"
)


def _warmup_models() -> None:
    """
    Load the local models at startup instead of on the first user query.
    FlashRank's ONNX ranker and the fallback embeddings model both cost
    a few hundred ms of import/load time — paid once, off the request path.
    """
    try:
        from app.services.retrieval.ranking_service import _get_ranker
        _get_ranker()
        logfire.info("🔥 Warmed up FlashRank ranker.")
    except Exception as e:
        logfire.warning(f"FlashRank warm-up failed: {e}")

    try:
        from app.services.retrieval.embeddings import _init
        _init()
        logfire.info("🔥 Warmed up embedding model.")
    except Exception as e:
        logfire.warning(f"Embedding warm-up failed: {e}")

    # Probe the vector DB once so a dead cluster trips the circuit breaker at
    # boot (and gets logged loudly) rather than on the first user message.
    try:
        from app.services.retrieval.qdrant_service import search_enterprise_knowledge
        hits = search_enterprise_knowledge("warmup probe", limit=1)
        if hits:
            logfire.info("🔥 Vector DB reachable.")
        else:
            logfire.warning("🔥 Vector DB probe returned no results.")
    except Exception as e:
        logfire.warning(f"Vector DB warm-up failed: {e}")


@app.on_event("startup")
def startup_event():
    try:
        initialize_rails()
    except Exception as e:
        logfire.warning(f"NeMo Guardrails init warning: {e}")
    threading.Thread(target=_warmup_models, daemon=True, name="model-warmup").start()

class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str] = "default_user"
    
    
@app.get("/")
def home():
    return {"message": "Enterprise LangGraph RAG API is live."}


@app.get("/graph")
def get_graph_image():
    """
    Returns the Mermaid image of the agent's workflow.
    """
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image: {e}"}


def _run_guardrails(message: str, otel_ctx=None):
    """
    Executes the NeMo gate on a worker thread and measures its own duration.

    The gate is 1-3 sequential LLM calls (~2-8s) and is completely independent
    of retrieval, so it runs CONCURRENTLY with the whole RAG graph. If it fires,
    the graph's work is discarded and never returned to the client — safety is
    unchanged, the latency is just hidden.

    IMPORTANT: propagate ONLY the OpenTelemetry context (trace ids/span ids),
    never `contextvars.copy_context()`. Copying the whole Context drags the
    main thread's asyncio/nest-asyncio state into the worker, and NeMo then
    blocks forever trying to drive an event loop it does not own — observed as
    requests hanging well past the 120s client timeout.
    """
    token = otel_context.attach(otel_ctx) if otel_ctx is not None else None
    try:
        started = time.perf_counter()
        result = guard(message)
        return result, time.perf_counter() - started
    finally:
        if token is not None:
            otel_context.detach(token)


def _run_graph(initial_state, config, otel_ctx):
    """
    Run the RAG graph on a pool thread so the endpoint can read the gate's
    verdict WHILE the graph is still in flight.

    Same context rule as _run_guardrails: attach ONLY the OTel trace context
    (trace/span ids for logfire parenting) — never contextvars.copy_context().
    Returns (final_output, graph_seconds).
    """
    token = otel_context.attach(otel_ctx) if otel_ctx is not None else None
    try:
        started = time.perf_counter()
        output = rag_agent.invoke(initial_state, config=config)
        return output, time.perf_counter() - started
    finally:
        if token is not None:
            otel_context.detach(token)


@app.post("/query")
def query(request: QueryRequest):
    """
    Executes the LangGraph RAG flow with memory using a POST request.

    PERF:
      1. Gate 0 — literal jailbreak pre-filter runs inline (0ms, no threads,
         no Groq tokens). Obvious attacks return before any work starts.
      2. Gate 1 (NeMo) ∥ Gate 2 (RAG graph) run on separate pools — wall-clock
         is max(guardrails, graph), not their sum.
      3. The gate's verdict is read FIRST: a blocked request returns the moment
         guardrails fire instead of waiting for a graph whose output would be
         discarded (previously a 0ms block still paid full graph latency —
         observed 12.7s for a jailbreak refusal).
    """
    q = request.q
    thread_id = request.thread_id

    # Gate 0: deterministic literal jailbreak pre-filter — same patterns
    # guard() applies, checked here so an attack never even spawns a worker
    # or burns a planner/responder Groq call. guard() keeps its own copy of
    # this check as defence in depth.
    literal = match_jailbreak(q)
    if literal is not None:
        logfire.info(f"🛡️ Request blocked by guardrails (literal pre-filter) | thread={thread_id}")
        return {
            "question": q,
            "answer": literal,
            "thought_process": ["Intent: Guardrails Fired", "Retrieval: Skipped"],
            "status": "Blocked by guardrails.",
            "sources": [],
            "timings": {"graph_ms": 0, "guardrails_ms": 0, "total_ms": 0},
        }

    initial_state = {
        "messages": [{"role": "user", "content": q}],
        "current_query": q,
        "documents": [],
        "plan": ["Start"],
        "status": "Initializing Graph..."
    }
    
    # Configuration for Memory (Thread ID)
    config = {"configurable": {"thread_id": thread_id}}

    # Propagate ONLY the OTel trace context into the workers (see _run_guardrails).
    # Never contextvars.copy_context() here — it deadlocks NeMo.
    otel_ctx = otel_context.get_current()
    guard_future = _GUARD_POOL.submit(_run_guardrails, q, otel_ctx)
    graph_future = _GRAPH_POOL.submit(_run_graph, initial_state, config, otel_ctx)

    try:
        t_start = time.perf_counter()

        # Gate 1 FIRST: NeMo Guardrails — blocks off-topic, jailbreaks, and
        # handles dialog. Reading the gate before the graph is what makes
        # blocked responses fast; for PASSED requests this costs nothing
        # (wall-clock stays max(guard, graph) either way).
        # Bounded wait: the gate normally settles in 2-8s. If it wedges (LLM
        # outage, rate-limit storm) we fail OPEN — which is what guard() already
        # does on an exception — rather than hang the request indefinitely.
        guard_timed_out = False
        try:
            (rail_fired, rail_response), guard_seconds = guard_future.result(timeout=GUARD_TIMEOUT_S)
        except concurrent.futures.TimeoutError:
            logfire.error(f"🚨 Guardrails exceeded {GUARD_TIMEOUT_S}s — failing open.")
            rail_fired, rail_response, guard_seconds = False, None, GUARD_TIMEOUT_S
            guard_timed_out = True

        if rail_fired:
            # Stop waiting on the graph — its output would be discarded. A
            # queued graph is cancelled outright; one already running is
            # abandoned (its result is dropped by the pool) and the response
            # returns immediately.
            graph_future.cancel()
            logfire.info(f"🛡️ Request blocked by guardrails | thread={thread_id}")
            return {
                "question": q,
                "answer": rail_response,
                "thought_process": ["Intent: Guardrails Fired", "Retrieval: Skipped"],
                "status": "Blocked by guardrails.",
                "sources": [],
                "timings": {
                    "graph_ms": 0,
                    "guardrails_ms": round(guard_seconds * 1000),
                    "total_ms": round((time.perf_counter() - t_start) * 1000),
                },
            }

        # Gate passed — collect the graph (it has been running concurrently).
        final_output, graph_seconds = graph_future.result()

        timings = {
            "graph_ms": round(graph_seconds * 1000),
            "guardrails_ms": round(guard_seconds * 1000),
            "total_ms": round((time.perf_counter() - t_start) * 1000),
        }

        plan = list(final_output.get("plan") or [])
        if guard_timed_out:
            plan.append("⚠️ Guardrails timed out (fail-open)")

        return {
            "question": q,
            "answer": final_output.get("final_answer"),
            "thought_process": plan,
            "status": final_output.get("status"),
            "sources": final_output.get("documents", []),
            "timings": timings,
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        error_msg = str(e)
        print(f"❌ Backend Execution Failed: {error_msg}", flush=True)
        logfire.error(f"❌ Backend Execution Failed: {error_msg}")
        return {
            "question": q,
            "answer": f"⚠️ Backend Execution Error: {error_msg}",
            "thought_process": [f"Error ({type(e).__name__}): {error_msg}"],
            "status": "error",
            "sources": [],
            "timings": {},
        }
    # NOTE: no `finally: pool.shutdown(wait=True)` here. It would run before the
    # response reaches the client and block on a wedged gate thread — see the
    # _GUARD_POOL comment above. The shared pool outlives the request by design.
