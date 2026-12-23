from typing import List
from langgraph.types import Send  # or `from langgraph.constants import Send` on older versions
from langgraph.graph import END

from telegramegateway.agent.utils.state import AgentState, SubTask
from telegramegateway.agent.utils.models.llm import model
from telegramegateway.agent.utils.prompts import supervisor_agent_prompt
from pydantic import BaseModel


class RouterDecision(BaseModel):
    plan: List[SubTask]
    parallel: bool = True
    reasoning: str


router_model = supervisor_agent_prompt | model.with_structured_output(RouterDecision)

def supervisor_router(state: AgentState):
    if state.get("plan"):
        return {}

    decision = router_model.invoke({
        "messages": state["messages"]
    })

    agents = [task["agent"] for task in decision.plan]

    if len(agents) != len(set(agents)):
        raise ValueError(
            f"Supervisor generated duplicate agents: {agents}"
        )

    return {
        "plan": [
            {
                "agent": task["agent"],
                "instruction": task["instruction"],
            }
            for task in decision.plan
        ],
        "parallel": decision.parallel,
        "reasoning": decision.reasoning,
    }

def route_supervisor(state: AgentState):

    plan = state.get("plan") or []

    if not plan:
        return END

    def is_done(task: SubTask) -> bool:

        if task["agent"] == "robin":
            return state.get("robin_answer") is not None

        if task["agent"] == "nami":
            return state.get("nami_answer") is not None

        

        return True

    remaining = [
        task
        for task in plan
        if not is_done(task)
    ]

    if not remaining:
        return END

    research = [
        task
        for task in remaining
        if task["agent"] in (
            "robin",
            "nami",
        )
    ]

    if research:
        return [
            Send(
                task["agent"],
                {
                    "messages": state["messages"],
                    (
                        "robin_instruction"
                        if task["agent"] == "robin"
                        else "nami_instruction"
                    ): task["instruction"],
                }
            )
            for task in research
        ]

    return END
