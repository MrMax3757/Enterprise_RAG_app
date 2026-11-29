from app.agents.state import AgentState
from app.gateway import get_langchain_llm
import logfire

# Portkey-backed LLM: fallback + cache + retry — capped at 32 tokens for sub-second routing
llm = get_langchain_llm(feature="planner", max_tokens=32)

_FAST_GREETINGS = {"hi", "hello", "hey", "yo", "sup", "good morning", "good afternoon", "good evening", "thanks", "thank you", "bye", "goodbye"}

def planner_node(state: AgentState):
    """
    The Planner determines if a search is needed based on the ENTIRE conversation.
    """
    user_message = state["messages"][-1]["content"] if state["messages"] else ""

    # 0ms fast-path for trivial greetings/farewells
    if user_message.strip().lower().rstrip("!?.") in _FAST_GREETINGS:
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally (fast-path)...",
            "plan": ["Intent: Conversational/Fast-Path", "Retrieval: Skipped"]
        }

    # Get the conversation history (excluding the latest message)
    history = ""
    for msg in state["messages"][:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"
    
    prompt = f"""
    You are an intelligent Assistant Planner. 
    Analyze the conversation history and the latest user message.
    
    CONVERSATION HISTORY:
    {history}
    
    LATEST MESSAGE:
    "{user_message}"
    
    Task:
    1. If the latest message is a greeting (hi, hello) or a question that can be answered using ONLY the conversation history above (e.g., "what is my name"), respond with 'CONVERSATIONAL'.
    2. If it is a technical question about Kubernetes, Intel, or Networking that requires fresh documentation, output a refined search query.
    
    Output ONLY 'CONVERSATIONAL' or the search query.
    """
    
    with logfire.span("🧠 Planner Decision"):
        try:
            decision = llm.invoke(prompt).content.strip()
            logfire.info(f"Intent identified: {decision}")
        except Exception as e:
            logfire.warning(f"Planner LLM failed ({e}), defaulting to direct query.")
            decision = user_message
    
    if decision == "CONVERSATIONAL":
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally (using memory)...",
            "plan": ["Intent: Conversational/Memory", "Retrieval: Skipped"]
        }
    
    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"]
    }