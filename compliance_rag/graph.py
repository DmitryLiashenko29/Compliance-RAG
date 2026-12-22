"""LangGraph orchestrator connecting the four agents to the configured model.

Workflow:
  START -> plan (PlannerAgent) -> retrieve (RetrieverAgent) -> critic (CriticAgent)
        -> [if search_more & attempts < 2 -> retrieve] else -> answer (AnswerAgent) -> END
"""
from __future__ import annotations

from time import perf_counter
from typing import Any, Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from compliance_rag.answer_agent import AnswerAgent
from compliance_rag.critic_agent import CriticAgent
from compliance_rag.critic_agent.critic_agent import INVALID_CRITIC_RESPONSE, DecisionType, VersionRelationType
from compliance_rag.data_agent.embedding import ToSStore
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

    critic_decision: DecisionType
    critic_reason: str
    confirmed_evidence_ids: list[str]
    version_relation: VersionRelationType
    confirmed_parts: list[dict[str, Any]]
    missing_info: str
    missing_step_ids: list[str]
    clarification_question: str
    critic_trace: list[dict[str, Any]]
    follow_up_query: str
    answer: str


def build_rag_graph(
    store: ToSStore,
    llm: BaseChatModel | None = None,
    top_k: int = 4,
):
    """Compile the LangGraph StateGraph wiring Planner, Retriever, Critic, and Answer."""
    planner = PlannerAgent(llm=llm)
    retriever = RetrieverAgent(store=store, llm=llm)
    critic = CriticAgent(llm=llm)
    answerer = AnswerAgent(llm=llm)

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
            "critic_trace": [],
        }

    def retrieve_node(state: RAGState) -> dict[str, Any]:
        attempts = state.get("attempts", 0)
        existing = {h["chunk_id"]: dict(h) for h in state.get("evidence", [])}
        if attempts == 0:
            queries = [(s["text"], [s["id"]]) for s in state["plan_steps"] if s["type"] == "lookup"]
            mode = state.get("version_mode", "latest")
        else:
            queries = [(state["follow_up_query"], state.get("missing_step_ids", []))]
            mode = "all"

        for q, step_ids in queries:
            hits = retriever.search(
                query=q,
                k=top_k,
                mode=mode,
                company=state.get("company"),
                doc_id=state.get("doc_id"),
            )
            for h in hits:
                hit = existing.setdefault(h["chunk_id"], dict(h))
                hit["step_ids"] = list(dict.fromkeys([*hit.get("step_ids", []), *step_ids]))
                hit["retrieval_attempt"] = hit.get("retrieval_attempt", attempts + 1)

        # The planner caps the number of lookups. Keep all top_k hits from the retry.
        return {
            "evidence": list(existing.values()),
            "attempts": attempts + 1,
        }

    def critic_node(state: RAGState) -> dict[str, Any]:
        attempts = state.get("attempts", 1)
        exhausted = attempts >= MAX_RETRIEVAL_ATTEMPTS
        started = perf_counter()
        verdict = critic.evaluate(
            question=state["question"],
            evidence=state.get("evidence", []),
            plan_steps=state.get("plan_steps"),
            search_exhausted=exhausted,
            history=state.get("history"),
            version_mode="all" if attempts > 1 else state.get("version_mode", "latest"),
            attempt=attempts,
        )
        # An identical query can still be useful when expanding latest to all.
        if verdict.decision == "search_more" and state.get("version_mode") == "all":
            previous = {" ".join(q.casefold().split()) for q in state["sub_queries"]}
            if " ".join(verdict.follow_up_query.casefold().split()) in previous:
                verdict.decision = "insufficient"
                verdict.follow_up_query = ""
                verdict.reason += " Повтор того же поиска не добавит сведений."
        trace = {
            "attempt": attempts, "decision": verdict.decision, "reason": verdict.reason,
            "follow_up_query": verdict.follow_up_query, "version_relation": verdict.version_relation,
            "elapsed_ms": round((perf_counter() - started) * 1000, 2),
        }
        return {
            "critic_trace": [*state.get("critic_trace", []), trace],
            "confirmed_parts": [p.model_dump() for p in verdict.confirmed_parts],
            "missing_info": verdict.missing_info,
            "missing_step_ids": verdict.missing_step_ids,
            "clarification_question": verdict.clarification_question,
            "critic_decision": verdict.decision,
            "critic_reason": verdict.reason,
            "confirmed_evidence_ids": verdict.confirmed_evidence_ids,
            "version_relation": verdict.version_relation,
            "follow_up_query": verdict.follow_up_query,
        }

    def answer_node(state: RAGState) -> dict[str, Any]:
        if state.get("critic_reason") == INVALID_CRITIC_RESPONSE:
            return {"answer": INVALID_CRITIC_RESPONSE}
        if state.get("critic_decision") == "clarify" and state.get("clarification_question"):
            return {"answer": state["clarification_question"]}
        if state.get("version_relation") == "conflict" and not state.get("confirmed_evidence_ids"):
            return {"answer": "В найденных правилах есть противоречие. Не удалось установить, "
                              "какая редакция применима. Уточните документ и дату."}
        answer = answerer.generate(
            question=state["question"],
            evidence=state.get("evidence", []),
            critic_decision=state.get("critic_decision", "pass"),
            critic_reason=" ".join(dict.fromkeys(filter(None, (
                state.get("critic_reason"), state.get("missing_info"),
            )))),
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
