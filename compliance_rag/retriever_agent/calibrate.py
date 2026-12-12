"""Similarity threshold calibration helper using local embeddings & RetrieverAgent."""
from __future__ import annotations

from compliance_rag.retriever_agent.retriever_agent import RetrieverAgent, demo_chunks


def best_score(agent: RetrieverAgent, question: str) -> float | None:
    hits = agent.search(question, k=1, mode="all", min_score=-1)
    return hits[0]["score"] if hits else None


if __name__ == "__main__":
    with_answer = ["Сколько дней хранятся логи сейчас?"]
    without_answer = ["Какая сегодня погода в Москве?"]

    retriever = RetrieverAgent(chunks=demo_chunks())
    print("With answer:   ", [(q, best_score(retriever, q)) for q in with_answer])
    print("Without answer:", [(q, best_score(retriever, q)) for q in without_answer])
