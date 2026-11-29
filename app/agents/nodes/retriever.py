import logfire
from app.agents.state import AgentState
from app.services.retrieval.qdrant_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_documents

def retrieve_node(state: AgentState):
    """
    Performs vector search and semantic reranking for technical queries.

    PERF: this node fans out from START and runs CONCURRENTLY with the planner,
    so it must not depend on `current_query` (the planner has not run yet) and
    must not write `status` (two writers to a non-annotated key in one superstep
    raises InvalidUpdateError). It reads the raw user message instead — the
    planner's refined query would only save a small amount of re-ranking work,
    and waiting for it would put the 1.8s planner call back on the critical path.
    """
    query = state["messages"][-1]["content"] if state["messages"] else state.get("current_query", "")

    # Standard Retrieval Logic
    with logfire.span("🔍 Knowledge Retrieval"):
        logfire.info(f"Searching Qdrant for: {query}")
        raw_results = search_enterprise_knowledge(query, limit=8)
        logfire.info(f"Retrieved {len(raw_results)} candidates from Vector DB")

        if not raw_results:
            # Fail loud instead of silently answering from parametric memory.
            logfire.warning("No chunks returned — vector DB unreachable or collection empty.")
            return {
                "documents": [],
                "plan": ["Context Retrieved: ⚠️ 0 chunks (vector DB unreachable?)"],
            }

        doc_contents = [doc['content'] for doc in raw_results]

        with logfire.span("⚖️ Semantic Reranking"):
            reranked_contents = rerank_documents(query, doc_contents, top_n=5)
            logfire.info("Reranking complete. Kept top 5 most relevant chunks.")

        formatted_docs = [f"CONTENT: {doc}" for doc in reranked_contents]

    # NOTE: `plan` is Annotated[list, operator.add] — return a DELTA only.
    return {
        "documents": formatted_docs,
        "plan": ["Context Retrieved"]
    }
