from langgraph.graph import END
from telegramegateway.agent.utils.state import AgentState
from telegramegateway.agent.utils.models.llm import model
from telegramegateway.agent.utils.nami.prompt import nami_agent_prompt
from langgraph.prebuilt import ToolNode
from langchain_core.messages import AIMessage
from telegramegateway.agent.utils.nami.tools import search_tool
tools = [search_tool]
tool_node = ToolNode(tools)
model_with_tools = model.bind_tools(tools)


# 3. Define the Node Functions
def call_model(state: AgentState):
    agent_chain = nami_agent_prompt | model_with_tools

    response = agent_chain.invoke({
        "messages": state["messages"],
        "instruction": state.get("nami_instruction"),  # <-- the sub-query, not raw user msg
        "summary": state.get("summary", "No previous summary available."),
    })

    updates = {"messages": [response]}

    # Only write the final answer once the model is done calling tools
    if not (isinstance(response, AIMessage) and response.tool_calls):
        updates["nami_answer"] = response.content

    return updates


def should_continue(state: AgentState):
    """Determines if the LLM wants to call a tool or finish."""
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"

    return END

