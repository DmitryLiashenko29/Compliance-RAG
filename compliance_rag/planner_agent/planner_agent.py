"""Part 2a: Planner Agent (LangChain + Local Qwen LLM).

Decomposes complex or follow-up user questions into an executable, cycle-free
list of lookup/synthesis sub-queries and chooses version scope ("latest" | "all").
"""
from __future__ import annotations

import re
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from compliance_rag.llm import extract_json, get_agent_llm

_VERSION_HINT_RE = re.compile(
    r"\b(изменил\w*|изменени\w*|сравн\w*|верси\w*|редакци\w*|раньше|ранее|"
    r"changed?|diff\w*|compar\w*|version\w*|edition\w*|previous\w*|r1|r2|y1|y2|202\d)\b",
    re.IGNORECASE,
)
_MULTI_PART_RE = re.compile(
    r"(?:\b(?:and|vs\.?|versus|both|difference|compare|одновременно|различ\w*|отлич\w*|сравн\w*)\b|\s+и\s+|;)",
    re.IGNORECASE,
)

PLANNER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are the Planner Agent in a Terms-of-Service Compliance RAG system.\n"
            "Break the user's question into an executable search plan.\n"
            "Return ONLY a JSON object:\n"
            '{{"version_mode": "latest" | "all", "sub_queries": ['
            '{{"id": "q1", "text": "...", "type": "lookup", "depends_on": []}}]}}\n\n'
            "Rules:\n"
            '1. Each step has "id", "text", "type" ("lookup" or "synthesis"), and "depends_on".\n'
            '2. "lookup" searches documents for facts; "synthesis" compares or summarizes other steps '
            'and MUST have a non-empty "depends_on".\n'
            "3. Keep at most 3 lookup steps. No cycles.\n"
            '4. Use version_mode="latest" for current rules, or "all" for version comparisons, '
            "changes, or specific past editions (e.g. R1 vs R2, Y1 vs Y2, 2022 vs 2023).\n"
            "5. Resolve pronouns/ellipses from chat history so every step text is self-contained.\n"
            "6. If the document may be in English while the question is in Russian, include key English policy terms.\n"
            "7. Output strictly valid JSON only, without explanations.",
        ),
        ("human", "Chat history:\n{history_text}\n\nUser question: {question}"),
    ]
)


def _format_history(history: list[dict[str, str]] | None) -> str:
    if not history:
        return "(none)"
    lines = []
    for msg in history[-6:]:
        role = msg.get("role", "user")
        content = msg.get("content", "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "(none)"


def _fallback_version_mode(question: str) -> Literal["latest", "all"]:
    return "all" if _VERSION_HINT_RE.search(question) else "latest"


class PlannerAgent:
    """Query planner backed exclusively by the shared local Qwen LLM."""

    def __init__(self, llm: BaseChatModel | None = None) -> None:
        self._llm = llm

    @property
    def llm(self) -> BaseChatModel:
        if self._llm is None:
            self._llm = get_agent_llm("planner")
        return self._llm

    def _validate_plan(self, raw_plan: Any) -> tuple[bool, str | None]:
        if not isinstance(raw_plan, dict) or "sub_queries" not in raw_plan:
            return False, "missing sub_queries"
        nodes = raw_plan["sub_queries"]
        if not isinstance(nodes, list) or len(nodes) == 0:
            return False, "sub_queries is empty or not a list"

        ids: set[str] = set()
        for n in nodes:
            if not isinstance(n, dict):
                return False, "plan node is not a dict"
            for field in ("id", "text", "type", "depends_on"):
                if field not in n:
                    return False, f"node missing field {field}"
            if n["type"] not in ("lookup", "synthesis"):
                return False, f"invalid type: {n['type']}"
            if not isinstance(n["depends_on"], list):
                return False, "depends_on is not a list"
            if n["id"] in ids:
                return False, f"duplicate id: {n['id']}"
            ids.add(n["id"])
            if not isinstance(n["text"], str) or not n["text"].strip():
                return False, f"empty text for node {n['id']}"

        for n in nodes:
            for dep in n["depends_on"]:
                if dep not in ids:
                    return False, f"node {n['id']} depends on unknown {dep}"
            if n["type"] == "synthesis" and not n["depends_on"]:
                return False, f"synthesis node {n['id']} has empty depends_on"

        return True, None

    def _topo_levels(self, nodes: list[dict[str, Any]]) -> list[list[dict[str, Any]]] | None:
        """Return topological levels [[node, ...], ...] or None if a cycle exists."""
        indeg = {n["id"]: len(n["depends_on"]) for n in nodes}
        children: dict[str, list[str]] = {n["id"]: [] for n in nodes}
        by_id = {n["id"]: n for n in nodes}
        for n in nodes:
            for dep in n["depends_on"]:
                children[dep].append(n["id"])

        level = [nid for nid, d in indeg.items() if d == 0]
        levels: list[list[dict[str, Any]]] = []
        visited = 0
        while level:
            levels.append([by_id[nid] for nid in level])
            visited += len(level)
            next_level = []
            for nid in level:
                for child in children[nid]:
                    indeg[child] -= 1
                    if indeg[child] == 0:
                        next_level.append(child)
            level = next_level

        if visited != len(nodes):
            return None
        return levels

    def _topo_sort(self, nodes: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
        levels = self._topo_levels(nodes)
        if levels is None:
            return None
        return [n for lvl in levels for n in lvl]

    def _fallback_plan(self, user_question: str) -> list[dict[str, Any]]:
        return [{"id": "q1", "text": user_question, "type": "lookup", "depends_on": []}]

    def _normalize_nodes(self, raw_nodes: Any) -> list[dict[str, Any]]:
        """Normalize small-model output (list of strings or partial dicts) into full plan steps."""
        if not isinstance(raw_nodes, list):
            return []
        normalized: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_nodes[:4], start=1):
            if isinstance(item, str) and item.strip():
                normalized.append(
                    {"id": f"q{idx}", "text": item.strip(), "type": "lookup", "depends_on": []}
                )
            elif isinstance(item, dict) and str(item.get("text", "")).strip():
                step_type = str(item.get("type", "lookup")).strip().lower()
                if step_type not in ("lookup", "synthesis"):
                    step_type = "lookup"
                deps = item.get("depends_on") if isinstance(item.get("depends_on"), list) else []
                normalized.append(
                    {
                        "id": str(item.get("id") or f"q{idx}").strip(),
                        "text": str(item["text"]).strip(),
                        "type": step_type,
                        "depends_on": [str(d).strip() for d in deps if str(d).strip()],
                    }
                )
        return normalized

    def _is_simple_single_query(self, question: str, history: list[dict[str, str]] | None) -> bool:
        """Fast-path: skip Planner LLM call for short, standalone, single-fact questions."""
        if history:
            return False
        if len(question) > 140:
            return False
        if _VERSION_HINT_RE.search(question) or _MULTI_PART_RE.search(question):
            return False
        return True

    def plan_with_mode(
        self,
        user_question: str,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[list[dict[str, Any]], Literal["latest", "all"]]:
        """Return (ordered_plan_steps, version_mode)."""
        question = user_question.strip()
        if self._is_simple_single_query(question, history):
            return self._fallback_plan(question), "latest"

        chain = PLANNER_PROMPT | self.llm
        raw_msg = chain.invoke({"history_text": _format_history(history), "question": question})
        raw_text = raw_msg.content if isinstance(raw_msg.content, str) else str(raw_msg.content)
        parsed = extract_json(raw_text) or {}

        mode = str(parsed.get("version_mode", "")).lower().strip()
        if mode not in ("latest", "all"):
            mode = _fallback_version_mode(question)
        elif mode == "latest" and _fallback_version_mode(question) == "all":
            mode = "all"

        normalized = self._normalize_nodes(parsed.get("sub_queries"))
        candidate = {"sub_queries": normalized}
        ok, _ = self._validate_plan(candidate)
        if not ok:
            return self._fallback_plan(question), mode  # type: ignore[return-value]

        ordered = self._topo_sort(normalized)
        if ordered is None:
            return self._fallback_plan(question), mode  # type: ignore[return-value]
        return ordered, mode  # type: ignore[return-value]

    def plan(
        self,
        user_question: str,
        history: list[dict[str, str]] | None = None,
    ) -> list[dict[str, Any]]:
        """Return topologically ordered list of plan steps."""
        steps, _ = self.plan_with_mode(user_question, history=history)
        return steps
