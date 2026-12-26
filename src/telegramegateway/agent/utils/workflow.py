
from langgraph.graph import StateGraph, END, START

from telegramegateway.agent.utils.nodes import (
    supervisor_router,
    route_supervisor,
    security_guard,
    route_security,
    security_blocked_node,
)

from telegramegateway.agent.utils.state import AgentState


def build_workflow(robin, nami):

    workflow = StateGraph(AgentState)

    # Nodes
    workflow.add_node("security_guard", security_guard)
    workflow.add_node("security_blocked", security_blocked_node)
    workflow.add_node("supervisor", supervisor_router)
    workflow.add_node("robin", robin)
    workflow.add_node("nami", nami)

    # Entry point: security first
    workflow.add_edge(START, "security_guard")

    # Security routing
    workflow.add_conditional_edges(
        "security_guard",
        route_security,
        {
            "supervisor": "supervisor",
            "security_blocked": "security_blocked",
        },
    )

    workflow.add_edge("security_blocked", END)

    # Supervisor routing
    workflow.add_conditional_edges(
        "supervisor",
        route_supervisor,
    )

    # Agent execution returns to supervisor
    workflow.add_edge("robin", "supervisor")
    workflow.add_edge("nami", "supervisor")

    return workflow
