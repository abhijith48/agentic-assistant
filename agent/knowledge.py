"""A tiny in-memory semantic search over a markdown knowledge base.

This is the same retrieval idea as a full RAG system (embed chunks, embed the
query, rank by cosine similarity) — kept dependency-light with NumPy so the
*mechanics* are visible. The agent calls this through the `document_search` tool.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import List, Tuple

import numpy as np

from .config import settings

KB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base.md")


def _split(text: str) -> List[str]:
    """Split the knowledge base into chunks on markdown sub-headings."""
    chunks, current = [], []
    for line in text.splitlines():
        if line.startswith("## ") and current:
            chunks.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        chunks.append("\n".join(current).strip())
    return [c for c in chunks if c]


def _embed(texts: List[str]) -> np.ndarray:
    from langchain_openai import OpenAIEmbeddings

    embedder = OpenAIEmbeddings(model=settings.embed_model, api_key=settings.openai_api_key)
    vectors = embedder.embed_documents(texts)
    return np.array(vectors, dtype=np.float32)


@lru_cache(maxsize=1)
def _index() -> Tuple[Tuple[str, ...], np.ndarray]:
    """Build (and cache) the chunk list and their embedding matrix once."""
    settings.require_key()
    with open(KB_PATH, "r", encoding="utf-8") as fh:
        chunks = _split(fh.read())
    matrix = _embed(chunks)
    # Normalize so a dot product equals cosine similarity.
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9
    return tuple(chunks), matrix


def search(query: str, k: int = 2) -> List[str]:
    """Return the k most relevant knowledge-base chunks for the query."""
    chunks, matrix = _index()
    q = _embed([query])[0]
    q /= np.linalg.norm(q) + 1e-9
    scores = matrix @ q
    top = np.argsort(scores)[::-1][:k]
    return [chunks[i] for i in top]
