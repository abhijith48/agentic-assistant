"""Run the agent and expose its reasoning trace.

The trace is the whole point of a portfolio agent: you can see *which* tools the
model chose, in what order, and how it combined their results into an answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from langchain_core.messages import HumanMessage

from .config import settings
from .graph import build_graph


@dataclass
class Step:
    kind: str          # "tool_call" or "tool_result" or "final"
    detail: str


@dataclass
class AgentRun:
    question: str
    answer: str
    trace: List[Step] = field(default_factory=list)


def run(question: str) -> AgentRun:
    """Run the agent on a question and return the answer plus a readable trace."""
    app = build_graph()
    # recursion_limit caps how many agent<->tools loops can happen, a simple
    # safeguard against a model that never decides to stop.
    result = app.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={"recursion_limit": settings.max_steps * 2},
    )

    trace: List[Step] = []
    for msg in result["messages"]:
        for call in getattr(msg, "tool_calls", None) or []:
            trace.append(Step("tool_call", f"{call['name']}({call['args']})"))
        if msg.__class__.__name__ == "ToolMessage":
            preview = msg.content.replace("\n", " ")
            trace.append(Step("tool_result", preview[:160]))

    final = result["messages"][-1].content
    trace.append(Step("final", final))
    return AgentRun(question=question, answer=final, trace=trace)
