from typing import TypedDict, List, Annotated
import operator


class AgentState(TypedDict):
    # Using Annotated with operator.add ensures that messages 
    # are appended to the history rather than replaced.
    messages: Annotated[List[dict], operator.add]
    current_query: str
    documents: List[str]
    # `plan` MUST be Annotated as well: the planner and retriever run in the
    # SAME superstep (fan-out), so two nodes write it concurrently — a plain
    # List[str] raises InvalidUpdateError ("only one value per step").
    # Nodes therefore return only their own delta.
    plan: Annotated[List[str], operator.add]
    status: str
    final_answer: str