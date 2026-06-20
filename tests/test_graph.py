"""Tests for graph construction and routing logic — no API calls.

We can't run the LLM without a key, but we can verify the graph compiles and that
the routing function sends tool-call messages to the tools node and plain answers
to the end.
"""

from langchain_core.messages import AIMessage
from langgraph.graph import END

from agent.graph import _should_continue, build_graph


def test_graph_compiles():
    app = build_graph()
    assert app is not None


def test_router_finishes_on_plain_answer():
    state = {"messages": [AIMessage(content="Here is the answer.")]}
    assert _should_continue(state) == END


def test_router_routes_to_tools_on_tool_call():
    msg = AIMessage(
        content="",
        tool_calls=[{"name": "calculator", "args": {"expression": "1+1"}, "id": "t1"}],
    )
    state = {"messages": [msg]}
    assert _should_continue(state) == "tools"
