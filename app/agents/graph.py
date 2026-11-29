from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from app.agents.state import AgentState
from app.agents.nodes.planner import planner_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.nodes.responder import generate_node


# 1. Initialize the State Graph
workflow = StateGraph(AgentState)


# 2. Define the Nodes
workflow.add_node("planner", planner_node)
workflow.add_node("retriever", retrieve_node)
workflow.add_node("responder", generate_node)

# 3. Define the Edges & Routing Logic
#
# PERF: planner (LLM intent call) and retriever (embed + vector search + rerank)
# are independent, so they fan out from START and run CONCURRENTLY in the same
# superstep. LangGraph's Pregel superstep acts as a barrier, so `responder`
# (fan-in) only executes once BOTH have finished.
#
# The responder decides how to use the result: if the planner marked the turn
# as CONVERSATIONAL it ignores `documents` and answers from memory instead.
# Retrieval on a conversational turn is therefore speculative but free — it
# never adds to wall-clock latency.
workflow.add_edge(START, "planner")
workflow.add_edge(START, "retriever")

workflow.add_edge("planner", "responder")
workflow.add_edge("retriever", "responder")
workflow.add_edge("responder", END)


# --- MEMORY UPGRADE ---
# MemorySaver allows the agent to remember conversations based on 'thread_id'
checkpointer = MemorySaver()


# 4. Compile the Graph with Memory
rag_agent = workflow.compile(checkpointer=checkpointer)