import json
import logging
from typing import List

from pydantic import BaseModel

from langgraph.types import Send
from langgraph.graph import END

from langchain_core.messages import HumanMessage, SystemMessage

from telegramegateway.agent.utils.state import AgentState, SubTask
from telegramegateway.agent.utils.models.llm import model
from telegramegateway.agent.utils.prompts import supervisor_agent_prompt
from telegramegateway.agent.utils.guard import (
    SecurityAssessment,
    redact_message,
    extract_text,
    SECURITY_SYSTEM_PROMPT,
)
class RouterDecision(BaseModel):
    plan: List[SubTask]
    parallel: bool = True
    reasoning: str

logger = logging.getLogger(__name__)

router_model = supervisor_agent_prompt | model.with_structured_output(RouterDecision)



# Use structured output for security classification.
security_model = model.with_structured_output(
    SecurityAssessment
)


async def security_guard(state: AgentState):

    messages = state.get("messages", [])

    # Find the latest user message.
    user_messages = [
        message
        for message in messages
        if isinstance(message, HumanMessage)
    ]

    if not user_messages:
        return {
            "security_blocked": False,
            "security_reason": "",
        }

    latest_message = user_messages[-1]

    # 1. Redact secrets BEFORE sending content to the LLM.
    cleaned_message, detected_secrets = redact_message(
        latest_message
    )

    text = extract_text(cleaned_message.content)

    # 2. LLM-based prompt injection detection.
    if text.strip():
        try:
            assessment = await security_model.ainvoke([
                SystemMessage(content=SECURITY_SYSTEM_PROMPT),
                HumanMessage(
                    content=json.dumps({
                        "untrusted_content": text
                    }, ensure_ascii=False)
                ),
            ])

        except Exception:
            logger.exception("Security inspection failed")

            # Fail closed.
            return {
                "security_blocked": True,
                "security_reason": (
                    "Security inspection unavailable."
                ),
            }

        logger.info(
            "Security: malicious=%s confidence=%.2f "
            "secrets=%s",
            assessment.is_malicious,
            assessment.confidence,
            detected_secrets,
        )

        if (
            assessment.is_malicious
            and assessment.confidence >= 0.80
        ):
            return {
                "security_blocked": True,
                "security_reason": assessment.explanation,
            }

    # 3. Replace the original message with its sanitized version.
    secured_messages = list(messages)

    for index in range(len(secured_messages) - 1, -1, -1):
        if secured_messages[index] is latest_message:
            secured_messages[index] = cleaned_message
            break

    return {
        "messages": secured_messages,
        "security_blocked": False,
        "security_reason": "",
    }



def route_security(state: AgentState):

    if state.get("security_blocked", False):
        return "security_blocked"

    return "supervisor"

def security_blocked_node(state: AgentState):

    return {
        "robin_answer": (
            "I couldn't process this request because "
            "it failed a security check."
        ),
        "security_blocked": True,
    }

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
