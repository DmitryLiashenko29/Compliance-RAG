"""LangGraph orchestrator connecting the 4 separated agents on the local Qwen LLM.

Workflow:
  START -> plan (PlannerAgent) -> retrieve (RetrieverAgent) -> critic (CriticAgent)
        -> [if search_more & attempts < 2 -> retrieve] else -> answer (AnswerAgent) -> END
"""
from __future__ import annotations

from typing import Any, Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from compliance_rag.answer_agent import AnswerAgent
from compliance_rag.critic_agent import CriticAgent
from compliance_rag.data_agent.embedding import ToSStore
from compliance_rag.llm import get_llm
from compliance_rag.planner_agent import PlannerAgent
from compliance_rag.retriever_agent import RetrieverAgent

MAX_RETRIEVAL_ATTEMPTS = 2  # 1 initial pass + at most 1 critic follow-up pass


class RAGState(TypedDict, total=False):
    question: str
    history: list[dict[str, str]]
    company: str | None
    doc_id: str | None

    plan_steps: list[dict[str, Any]]
    sub_queries: list[str]
    version_mode: Literal["latest", "all"]
    evidence: list[dict[str, Any]]
    attempts: int

    critic_decision: Literal["pass", "search_more", "clarify", "insufficient"]
    critic_reason: str
    confirmed_evidence_ids: list[str]
    version_relation: Literal["none", "same", "changed_scope", "clarification", "unknown"]
    follow_up_query: str
    answer: str


def build_rag_graph(
    store: ToSStore,
    llm: BaseChatModel | None = None,
    top_k: int = 4,
):
    """Compile the LangGraph StateGraph wiring Planner, Retriever, Critic, and Answer."""
    model = llm or get_llm()
    planner = PlannerAgent(llm=model)
    retriever = RetrieverAgent(store=store, llm=model)
    critic = CriticAgent(llm=model)
    answerer = AnswerAgent(llm=model)

    def plan_node(state: RAGState) -> dict[str, Any]:
        steps, mode = planner.plan_with_mode(
            user_question=state["question"],
            history=state.get("history"),
        )
        lookup_queries = [s["text"] for s in steps if s.get("type") == "lookup"]
        if not lookup_queries:
            lookup_queries = [s["text"] for s in steps] or [state["question"].strip()]
        return {
            "plan_steps": steps,
            "sub_queries": lookup_queries,
            "version_mode": mode,
            "evidence": [],
            "attempts": 0,
        }

    def retrieve_node(state: RAGState) -> dict[str, Any]:
        attempts = state.get("attempts", 0)
        existing = list(state.get("evidence", []))
        seen_ids = {h["chunk_id"] for h in existing}

        if attempts == 0:
            queries = state.get("sub_queries") or [state["question"]]
            mode = state.get("version_mode", "latest")
        else:
            follow_up = state.get("follow_up_query", "").strip() or state["question"]
            queries = [follow_up]
            mode = "all"

        for q in queries:
            hits = retriever.search(
                query=q,
                k=top_k,
                mode=mode,
                company=state.get("company"),
                doc_id=state.get("doc_id"),
            )
            for h in hits:
                if h["chunk_id"] not in seen_ids:
                    seen_ids.add(h["chunk_id"])
                    existing.append(h)

        return {
            "evidence": existing[: top_k * 2 + 2],
            "attempts": attempts + 1,
        }

    def critic_node(state: RAGState) -> dict[str, Any]:
        attempts = state.get("attempts", 1)
        exhausted = attempts >= MAX_RETRIEVAL_ATTEMPTS
        verdict = critic.evaluate(
            question=state["question"],
            evidence=state.get("evidence", []),
            plan_steps=state.get("plan_steps"),
            search_exhausted=exhausted,
        )
        return {
            "critic_decision": verdict.decision,
            "critic_reason": verdict.reason,
            "confirmed_evidence_ids": verdict.confirmed_evidence_ids,
            "version_relation": verdict.version_relation,
            "follow_up_query": verdict.follow_up_query,
        }

    def answer_node(state: RAGState) -> dict[str, Any]:
        answer = answerer.generate(
            question=state["question"],
            evidence=state.get("evidence", []),
            critic_decision=state.get("critic_decision", "pass"),
            critic_reason=state.get("critic_reason", ""),
            confirmed_evidence_ids=state.get("confirmed_evidence_ids", []),
        )
        return {"answer": answer}

    def route_after_critic(state: RAGState) -> Literal["retrieve", "answer"]:
        if (
            state.get("critic_decision") == "search_more"
            and state.get("attempts", 1) < MAX_RETRIEVAL_ATTEMPTS
            and state.get("follow_up_query")
        ):
            return "retrieve"
        return "answer"

    workflow = StateGraph(RAGState)
    workflow.add_node("plan", plan_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("answer", answer_node)

    workflow.add_edge(START, "plan")
    workflow.add_edge("plan", "retrieve")
    workflow.add_edge("retrieve", "critic")
    workflow.add_conditional_edges(
        "critic",
        route_after_critic,
        {"retrieve": "retrieve", "answer": "answer"},
    )
    workflow.add_edge("answer", END)

    return workflow.compile()
