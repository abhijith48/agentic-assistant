"""The agent as a LangGraph state graph.

The graph has two nodes and one decision:

    ┌─────────┐   wants a tool?   ┌───────┐
    │  agent  │ ────────yes─────► │ tools │
    │  (LLM)  │ ◄───────────────  │       │
    └────┬────┘    results        └───────┘
         │ no tool needed
         ▼
       END (final answer)

- The **agent** node calls the LLM (with tools bound). The model either answers
  directly or emits tool calls.
- The **tools** node executes any requested tools and appends their results.
- A **conditional edge** loops back to the agent after tools run, so the model can
  reason over the new information — this loop is what makes it "agentic" rather
  than a single prompt.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from .config import settings
from .tools import ALL_TOOLS

SYSTEM_PROMPT = """You are a careful research assistant with access to tools.

Guidelines:
- For questions about Helios Robotics (products, pricing, warranty, support), ALWAYS
  use document_search before answering. Do not rely on prior knowledge for those.
- For any arithmetic, use the calculator tool rather than computing in your head.
- You may combine tools: e.g. look up a price with document_search, then compute a
  discounted total with calculator.
- When you have enough information, give a concise final answer and state the key
  numbers you used.
"""


class AgentState(TypedDict):
    """The graph's state is just the running message history. `add_messages`
    appends new messages instead of overwriting, so each node adds to the trace."""
    messages: Annotated[list[AnyMessage], add_messages]


def _build_llm():
    from langchain_openai import ChatOpenAI

    settings.require_key()
    llm = ChatOpenAI(
        model=settings.agent_model,
        temperature=0,
        api_key=settings.openai_api_key,
    )
    # Binding tools tells the model their names, descriptions, and argument schemas.
    return llm.bind_tools(ALL_TOOLS)


def _agent_node(state: AgentState) -> dict:
    """Call the LLM on the current message history."""
    llm = _build_llm()
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    response = llm.invoke(messages)
    return {"messages": [response]}


def _should_continue(state: AgentState) -> str:
    """Route: if the last message requested tools, go run them; otherwise finish."""
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END


def build_graph():
    """Compile the agent graph. Returns a runnable LangGraph app."""
    graph = StateGraph(AgentState)
    graph.add_node("agent", _agent_node)
    graph.add_node("tools", ToolNode(ALL_TOOLS))

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", _should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")  # after tools, let the agent reason again

    return graph.compile()
