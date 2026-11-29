import time
import logfire
from qdrant_client import QdrantClient
from qdrant_client.http import models
from app.config import settings
from app.services.retrieval.embeddings import embed_query


# Initialize Qdrant Client (skip extra version-check round-trip, enforce short timeout)
_SEARCH_TIMEOUT_S = 5.0

def _make_client() -> QdrantClient:
    return QdrantClient(
        url=settings.QDRANT_URL,
        api_key=settings.QDRANT_API_KEY,
        check_compatibility=False,
        timeout=_SEARCH_TIMEOUT_S,
    )

client = _make_client()

# ── Circuit breaker ────────────────────────────────────────────────────────────
# A dead/unreachable vector DB used to cost ~2.5s PER QUERY: attempt 1 fails on
# the TLS handshake, the client is rebuilt, attempt 2 fails again — and the
# caller got an empty result with no explanation. After _CB_THRESHOLD consecutive
# failures we fail fast for _CB_COOLDOWN_S so a broken cluster costs ~0ms
# instead of seconds on every turn (and only re-probes once per cooldown).
_CB_THRESHOLD = 2
_CB_COOLDOWN_S = 30.0
_failures = 0
_open_until = 0.0


def vector_db_available() -> bool:
    """True when the breaker is closed (searches will actually be attempted)."""
    return time.monotonic() >= _open_until


def search_enterprise_knowledge(query: str, limit: int = 8):
    """
    Performs a high-precision search in the enterprise knowledge base.
    Uses the modern query_points interface with 1 automatic reconnect retry.
    """
    global client, _failures, _open_until

    # Fail fast while the breaker is open — skip the embedding call too.
    if not vector_db_available():
        remaining = int(_open_until - time.monotonic())
        logfire.warning(f"🛑 Vector DB circuit OPEN — skipping search for {remaining}s.")
        return []

    query_vector = embed_query(query)

    for attempt in range(2):
        try:
            response = client.query_points(
                collection_name=settings.QDRANT_COLLECTION,
                query=query_vector,
                limit=limit,
                with_payload=True
            )

            _failures = 0
            return [
                {
                    "content": res.payload.get("text", ""),
                    "source": res.payload.get("source", "Unknown"),
                    "score": res.score
                }
                for res in response.points
            ]
        except Exception as e:
            if attempt == 0:
                logfire.warning(f"⚠️ Qdrant connection hiccup ({e}) — reconnecting once...")
                client = _make_client()
            else:
                _failures += 1
                if _failures >= _CB_THRESHOLD:
                    _open_until = time.monotonic() + _CB_COOLDOWN_S
                    logfire.error(
                        f"❌ Qdrant Search Failed ({_failures}x in a row) — "
                        f"circuit OPEN for {_CB_COOLDOWN_S:.0f}s: {e}"
                    )
                else:
                    logfire.error(f"❌ Qdrant Search Failed: {e}")
                return []
