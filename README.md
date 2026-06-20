# Agentic Assistant

A tool-using LLM **agent** built on [LangGraph](https://langchain-ai.github.io/langgraph/).
It reasons about a question, decides which tools to call, observes the results, and
loops until it can answer — the **ReAct** pattern made explicit as a state graph.

This is the orchestration layer that sits on top of retrieval: where my
[rag-qa-system](https://github.com/abhijith48/rag-qa-system) answers from one
document, this agent *decides when to retrieve at all*, and combines retrieval with
other tools (math, time) to solve multi-step questions.

---

## What makes it an agent (not just a prompt)

A single prompt does one thing. An agent **loops**: it can call a tool, look at the
result, and decide what to do next. That loop is the whole graph:

```
        ┌─────────┐   needs a tool?   ┌───────┐
 ───►   │  agent  │ ───────yes──────► │ tools │
        │  (LLM)  │ ◄───────────────  │       │
        └────┬────┘     results       └───────┘
             │ no tool needed
             ▼
           final answer
```

The model isn't told *which* tool to use — it reads each tool's description and
chooses. Good tool descriptions are prompt engineering; that's why each tool here is
documented for the model, not just for humans.

---

## The tools

| Tool | What it does | Needs API? |
|------|--------------|------------|
| `document_search` | Semantic search over an internal knowledge base (embeddings + cosine similarity) | yes (embeddings) |
| `calculator` | Safe arithmetic via an AST evaluator — no `eval()` | no |
| `current_datetime` | Returns the current date/time | no |

The interesting behaviour is **composition**: ask for a discounted price and the
agent calls `document_search` to find the unit price, then `calculator` to compute
the total — two tools, in order, from one question.

---

## Quick start

```bash
git clone https://github.com/abhijith48/agentic-assistant.git
cd agentic-assistant
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add OPENAI_API_KEY
```

```bash
python cli.py "What does a Helios Mover cost for 10 units after the volume discount?"
```

Example trace:

```
Q: What does a Helios Mover cost for 10 units after the volume discount?

── reasoning trace ──
  → calls document_search({'query': 'Helios Mover price volume discount'})
  ← result ## Pricing  The Helios Mover is sold at a base price of 38,000 EUR...
  → calls calculator({'expression': '38000 * 10 * 0.88'})
  ← result 334400

Answer: For 10 units, the base cost is 38,000 EUR x 10 = 380,000 EUR. With the 12%
volume discount, the total is 334,400 EUR.
```

The agent chose to retrieve, then calculate, then synthesize — no step was
hard-coded.

---

## Project layout

```
agent/
  config.py      env-driven settings
  knowledge.py   in-memory semantic search (NumPy cosine similarity)
  tools.py       the three tools (clear descriptions = prompt engineering)
  graph.py       the LangGraph state graph (agent + tools + routing)
  runner.py      runs the graph and extracts a readable trace
cli.py           run a question from the terminal
data/
  knowledge_base.md   sample knowledge base
tests/           tool + graph tests (no API calls)
```

**Stack:** Python · LangGraph · LangChain · OpenAI · NumPy · pytest

---

## Tests

```bash
pytest -q
```

Tests cover the safe calculator (including rejecting malicious input), the datetime
tool, the knowledge-base chunker, graph compilation, and the routing logic — all
**without API calls**, so they run fast and free.

---

## Design decisions

- **Explicit graph over a black-box agent.** Using `StateGraph` (rather than a
  prebuilt one-liner) makes the agent loop visible and debuggable — you can see
  exactly where routing happens.
- **A safe calculator.** Arithmetic is parsed to an AST and evaluated with a fixed
  operator allow-list — never `eval()`. Tools that touch real systems must be safe
  by construction.
- **Retrieval as a tool, not a wrapper.** The agent decides *whether* to retrieve,
  which is closer to how production assistants work than always-on RAG.
- **A visible trace.** Surfacing the tool calls makes the agent's reasoning
  auditable — the same instinct behind my prompt-evaluation work.

---

## How it connects to my other projects

- [prompt-eval-framework](https://github.com/abhijith48/prompt-eval-framework) — measures prompt quality
- [rag-qa-system](https://github.com/abhijith48/rag-qa-system) — retrieval over documents
- **agentic-assistant** (this repo) — orchestrates retrieval + other tools in a reasoning loop
- [prompt-library](https://github.com/abhijith48/prompt-library) — reusable, tested prompts

Together: engineer prompts → evaluate them → retrieve knowledge → orchestrate it all with an agent.

---

Built by [Abhijith B Lal](https://abhijith48.github.io) — Prompt Engineer (ex-NVIDIA).
