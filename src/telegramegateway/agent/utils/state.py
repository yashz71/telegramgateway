from typing import Annotated, List
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing import Literal


class SubTask(TypedDict):
    agent: Literal["robin", "nami"]
    instruction: str


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

    plan: List[SubTask] | None
    parallel: bool
    reasoning: str | None
    security_blocked: bool
    security_reason: str
    # Independent instructions for each agent
    robin_instruction: str | None
    nami_instruction: str | None

    # Independent agent outputs
    robin_answer: str | None
    nami_answer: str | None

    summary: str