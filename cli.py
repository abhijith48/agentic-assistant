"""Run the agent from the terminal and watch it reason.

Examples
--------
    python cli.py "What does a Helios Mover cost for 10 units after the volume discount?"
    python cli.py "How long does the Mover battery last, and what's that in minutes?"
"""

from __future__ import annotations

import sys

from rich.console import Console

from agent.runner import run

console = Console()


def main() -> int:
    if len(sys.argv) < 2:
        console.print("Usage: python cli.py \"your question\"")
        return 1

    question = " ".join(sys.argv[1:])
    console.print(f"[bold]Q:[/bold] {question}\n")

    result = run(question)

    console.print("[dim]── reasoning trace ──[/dim]")
    for step in result.trace[:-1]:
        if step.kind == "tool_call":
            console.print(f"  [cyan]→ calls[/cyan] {step.detail}")
        elif step.kind == "tool_result":
            console.print(f"  [green]← result[/green] {step.detail}")
    console.print()
    console.print(f"[bold green]Answer:[/bold green] {result.answer}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
