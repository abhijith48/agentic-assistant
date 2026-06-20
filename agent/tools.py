"""The agent's tools.

Each tool is a plain, well-documented function wrapped with @tool. The docstring
matters: the LLM reads it to decide *when* to call the tool and *what arguments* to
pass. Clear tool descriptions are prompt engineering — vague ones cause the agent to
misuse or skip the tool.

Two of the tools (calculator, current_datetime) are fully deterministic and need no
API, which makes them easy to unit-test. The third (document_search) reaches into
the knowledge base via semantic retrieval.
"""

from __future__ import annotations

import ast
import datetime as _dt
import operator

from langchain_core.tools import tool

from .knowledge import search

# --- a safe arithmetic evaluator (no eval()) --------------------------------

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported or unsafe expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression and return the numeric result.

    Use this for any math — addition, subtraction, multiplication, division,
    powers, percentages computed as arithmetic. Example expression: "38000 * 10 * 0.88".
    """
    try:
        result = _safe_eval(ast.parse(expression, mode="eval"))
    except Exception:
        return f"Could not evaluate '{expression}'. Use only numbers and + - * / ** %."
    # Render whole numbers without a trailing .0
    return str(int(result)) if result == int(result) else str(round(result, 6))


@tool
def current_datetime() -> str:
    """Return the current date and time in ISO format. Use this when the question
    depends on today's date or the current time."""
    return _dt.datetime.now().isoformat(timespec="seconds")


@tool
def document_search(query: str) -> str:
    """Search the internal Helios Robotics knowledge base and return the most
    relevant passages. Use this for any question about the company, its products,
    pricing, warranty, or support — do not answer those from memory."""
    hits = search(query, k=2)
    if not hits:
        return "No relevant information found in the knowledge base."
    return "\n\n---\n\n".join(hits)


ALL_TOOLS = [calculator, current_datetime, document_search]
