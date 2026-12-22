"""3-way evaluation runner comparing baseline, no_critic, and full_agentic modes."""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import tempfile
import time
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel, SimpleChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult

from compliance_rag.answer_agent import AnswerAgent
from compliance_rag.data_agent.demo_corpus import build_demo_documents
from compliance_rag.data_agent.embedding import ToSStore
from compliance_rag.graph import build_rag_graph
from compliance_rag.llm import (
    data_directory, embedding_usage, get_embeddings, get_llm, load_project_env, model_label, provider_error_detail,
)
from compliance_rag.planner_agent import PlannerAgent
from compliance_rag.retriever_agent import RetrieverAgent, baseline_rag
from compliance_rag.retriever_agent.calibrate import _HashEmbeddings
from eval.metrics import (
    abstention_f1,
    answer_correctness,
    citation_accuracy,
    citation_precision,
    citation_recall,
    classify_failure,
    detects_abstention,
    detects_version_change,
    faithfulness,
    hallucination_rate,
    judge_all_metrics,
    mrr,
    ndcg_at_k,
    operational_metrics,
    parse_citations,
    precision_at_k,
    recall_at_k,
    stale_citation_rate,
    version_conflict_detection,
    version_routing_accuracy,
)

DEFAULT_DATASET = Path("compliance_rag/critic_agent/benchmark.json")
DEFAULT_OUTPUT_DIR = Path("eval/runs")
DEFAULT_LEGALBENCH_SUMMARY = Path("eval/results/legalbench_privacyqa.json")
KP1_TARGETS = {"citation_accuracy_relaxed": 0.80, "faithfulness": 0.85, "version_conflict_recall": 0.70}
PUBLISHED_LEGALBENCH_BASELINES = [
    ("PrivacyQA", 0.0641, 0.2088, 0.3238),
    ("ContractNLI", 0.1253, 0.2979, 0.4559),
    ("CUAD", 0.0598, 0.2792, 0.4070),
    ("Overall (ALL)", 0.0497, 0.2130, 0.3451),
]
CSV_FIELDS = [
    "mode", "id", "type", "family", "question", "predicted_answer", "reference_answer",
    "required_evidence_ids", "retrieved_chunk_ids", "retrieved_versions", "parsed_citations",
    "critic_decision", "version_relation", "attempts", "retried", "latency_s", "llm_calls",
    "llm_input_tokens", "llm_output_tokens", "critic_trace",
    "precision_at_3", "precision_at_4", "precision_at_5", "precision_at_8",
    "recall_at_3", "recall_at_4", "recall_at_5", "recall_at_8", "mrr", "ndcg_at_5",
    "version_routing_accuracy", "citation_accuracy_exact", "citation_accuracy_relaxed",
    "citation_precision", "citation_recall", "stale_citation_rate", "faithfulness",
    "hallucination_rate", "answer_correctness", "expected_change", "predicted_change",
    "expected_abstain", "predicted_abstain", "failure_category", "composite_score", "error",
]


class _CountingChatModel(BaseChatModel):
    inner: Any
    call_count: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    model_config = {"arbitrary_types_allowed": True}

    @property
    def _llm_type(self) -> str:
        return f"counting::{getattr(self.inner, '_llm_type', 'chat')}"

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        self.call_count += 1
        result = self.inner._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        for generation in result.generations:
            usage = getattr(generation.message, "usage_metadata", None)
            if usage:
                self.input_tokens = (self.input_tokens or 0) + usage["input_tokens"]
                self.output_tokens = (self.output_tokens or 0) + usage["output_tokens"]
        return result


class OfflineMockLLM(SimpleChatModel):
    """Deterministic mock LLM for offline tests and smoke runs."""

    @property
    def _llm_type(self) -> str:
        return "offline_mock_llm"

    def _call(self, messages: list[BaseMessage], stop: list[str] | None = None, **kwargs: Any) -> str:
        prompt = "\n".join(str(m.content) for m in messages)
        low = prompt.lower()
        if "you are the planner agent" in low:
            q = prompt.split("User question:")[-1].strip()
            mode = "all" if any(k in q.lower() for k in ("изменил", "сравн", "r1", "r2", "y1", "y2", "2023")) else "latest"
            return json.dumps({"version_mode": mode, "sub_queries": [{"id": "q1", "text": q[:200], "type": "lookup", "depends_on": []}]}, ensure_ascii=False)
        if "you are the critic agent" in low:
            q_line = prompt.split("User question:")[-1].split("\n")[0].lower()
            exhausted = "search_exhausted: true" in low
            if len(q_line.strip()) < 30 or "2 июня 2023" in q_line:
                return json.dumps({"decision": "clarify", "reason": "Ambiguous question or duplicate date.", "version_relation": "changed_scope" if "2 июня 2023" in q_line else "unknown"})
            if any(k in q_line for k in ("сколько часов", "скольких часов", "штраф", "компенсаци")):
                return json.dumps({"decision": "insufficient" if exhausted else "search_more", "reason": "Numeric detail missing.", "follow_up_query": "" if exhausted else "enforcement deadline", "version_relation": "unknown"})
            is_diff = any(k in q_line for k in ("изменил", "сохранил", "убрали", "сравн", "y1", "r1"))
            ids = re.findall(r"^\[\d+\] id=(\S+) \|", prompt, re.MULTILINE)
            return json.dumps({"decision": "pass", "reason": "Excerpts reviewed.",
                               "confirmed_evidence_ids": ids,
                               "version_relation": "changed_scope" if is_diff else "none"})
        if "critic verdict: insufficient" in low:
            return "В выбранных материалах запрошенный срок или штраф отсутствует; данных недостаточно [1]."
        if "critic verdict: clarify" in low:
            return "Нужно уточнить платформу, тему или конкретную редакцию (SHA/время снимка) [1]."
        q_part = prompt.split("User question:")[-1].split("\n")[0].lower() if "User question:" in prompt else prompt.split("Question:")[-1].split("\n")[0].lower()
        if any(k in q_part for k in ("изменил", "сравн", "y1", "r1", "сохранил")):
            return "По сравнению с предыдущей редакцией формулировка изменилась [1][2]."
        return "Согласно предоставленным материалам, правило регулирует данный вопрос [1]."


def run_single_query(
    mode: str,
    q: dict[str, Any],
    store: ToSStore,
    retriever: RetrieverAgent,
    llm: _CountingChatModel,
    top_k: int = 4,
    graph: Any = None,
    planner: PlannerAgent | None = None,
    answerer: AnswerAgent | None = None,
) -> dict[str, Any]:
    q_text = str(q["question"])
    llm.call_count = 0
    llm.input_tokens = llm.output_tokens = None
    critic_trace = []
    t0 = time.perf_counter()
    error, answer, sources, decision, relation, attempts = "", "", [], "n/a", "none", 1

    try:
        if mode == "baseline":
            res = baseline_rag(retriever, q_text, k=top_k, llm=llm)
            answer, sources = str(res.get("answer", "")), list(res.get("sources", []))
        elif mode == "no_critic":
            steps, v_mode = (planner or PlannerAgent(llm=llm)).plan_with_mode(q_text)
            seen: set[str] = set()
            for lq in [s["text"] for s in steps if s.get("type") == "lookup"] or [q_text]:
                for h in retriever.search(lq, k=top_k, mode=v_mode):
                    if h["chunk_id"] not in seen:
                        seen.add(h["chunk_id"])
                        sources.append(h)
            sources = sources[: top_k * 2 + 2]
            answer = (answerer or AnswerAgent(llm=llm)).generate(q_text, sources, "pass", "Critic disabled.")
        elif mode == "full_agentic":
            out = (graph or build_rag_graph(store=store, llm=llm, top_k=top_k)).invoke({"question": q_text})
            answer, sources = str(out.get("answer", "")), list(out.get("evidence", []))
            decision = str(out.get("critic_decision", "pass"))
            relation = str(out.get("version_relation", "none"))
            attempts = int(out.get("attempts", 1))
            critic_trace = out.get("critic_trace", [])
        else:
            raise ValueError(f"Unsupported mode: {mode!r}")
    except Exception as exc:
        if provider_error_detail(exc):
            raise
        error = type(exc).__name__

    return {
        "answer": answer, "sources": sources, "critic_decision": decision, "version_relation": relation,
        "attempts": attempts, "retried": attempts > 1, "latency_s": round(time.perf_counter() - t0, 4),
        "llm_calls": llm.call_count, "error": error, "critic_trace": critic_trace,
        "llm_input_tokens": llm.input_tokens, "llm_output_tokens": llm.output_tokens,
    }


def score_query_record(
    mode: str,
    q: dict[str, Any],
    out: dict[str, Any],
    judge_llm: BaseChatModel | None = None,
    embeddings: Embeddings | None = None,
    judge_cache: dict[tuple[str, str, tuple[str, ...]], dict[str, float]] | None = None,
) -> dict[str, Any]:
    req_ids = list(q.get("required_evidence_ids", []))
    sources, answer = out["sources"], out["answer"]
    ref_answer = str(q.get("reference_answer", ""))
    expect_cur = q.get("type") in ("direct", "multi_evidence")
    exp_change = bool(q.get("requires_conflict_detection")) or q.get("type") == "version_change"
    exp_abstain = q.get("expected_behavior") == "abstain" or q.get("type") == "unanswerable"

    cite_acc = citation_accuracy(answer, sources, req_ids)
    chunk_ids = [s.get("chunk_id", "") for s in sources]
    cache_key = (answer, ref_answer, tuple(chunk_ids))
    if judge_cache is not None and cache_key in judge_cache:
        judged = judge_cache[cache_key]
    else:
        judged = judge_all_metrics(answer, ref_answer, sources, llm=judge_llm, embeddings=embeddings)
        if judge_cache is not None:
            judge_cache[cache_key] = judged
    faith = judged["faithfulness"]
    cprec = judged["citation_precision"]
    corr = judged["answer_correctness"]
    stale = stale_citation_rate(answer, sources, expect_current_only=expect_cur)
    pred_change = detects_version_change(answer, out.get("version_relation"))
    pred_abstain = detects_abstention(answer, out.get("critic_decision"))

    rec: dict[str, Any] = {
        "mode": mode, "id": q.get("id", ""), "type": q.get("type", ""), "family": q.get("family", ""),
        "question": q.get("question", ""), "reference_answer": ref_answer,
        "predicted_answer": answer, "required_evidence_ids": req_ids,
        "retrieved_chunk_ids": chunk_ids,
        "retrieved_versions": [s.get("version", "") for s in sources],
        "parsed_citations": [c.get("raw", "") for c in parse_citations(answer, sources)],
        "critic_decision": out["critic_decision"], "version_relation": out["version_relation"],
        "attempts": out["attempts"], "retried": out["retried"], "latency_s": out["latency_s"],
        "llm_calls": out["llm_calls"], "error": out["error"],
        "llm_input_tokens": out.get("llm_input_tokens"), "llm_output_tokens": out.get("llm_output_tokens"),
        "critic_trace": json.dumps(out.get("critic_trace", []), ensure_ascii=False),
        "precision_at_3": round(precision_at_k(sources, req_ids, 3), 4) if req_ids else None,
        "precision_at_4": round(precision_at_k(sources, req_ids, 4), 4) if req_ids else None,
        "precision_at_5": round(precision_at_k(sources, req_ids, 5), 4) if req_ids else None,
        "precision_at_8": round(precision_at_k(sources, req_ids, 8), 4) if req_ids else None,
        "recall_at_3": round(recall_at_k(sources, req_ids, 3), 4) if req_ids else None,
        "recall_at_4": round(recall_at_k(sources, req_ids, 4), 4) if req_ids else None,
        "recall_at_5": round(recall_at_k(sources, req_ids, 5), 4) if req_ids else None,
        "recall_at_8": round(recall_at_k(sources, req_ids, 8), 4) if req_ids else None,
        "mrr": round(mrr(sources, req_ids), 4) if req_ids else None,
        "ndcg_at_5": round(ndcg_at_k(sources, req_ids, 5), 4) if req_ids else None,
        "version_routing_accuracy": round(version_routing_accuracy(sources, expect_cur), 4) if expect_cur else None,
        "citation_accuracy_exact": round(cite_acc["exact"], 4) if req_ids else None,
        "citation_accuracy_relaxed": round(cite_acc["relaxed"], 4) if req_ids else None,
        "citation_precision": round(cprec, 4),
        "citation_recall": round(citation_recall(answer, sources, req_ids), 4) if req_ids else None,
        "stale_citation_rate": round(stale, 4) if expect_cur else None,
        "faithfulness": round(faith, 4), "hallucination_rate": round(hallucination_rate(faith), 4),
        "answer_correctness": round(corr, 4), "expected_change": exp_change, "predicted_change": pred_change,
        "expected_abstain": exp_abstain, "predicted_abstain": pred_abstain,
    }
    rec["failure_category"] = classify_failure(rec) or ""
    r5 = rec["recall_at_5"] if rec["recall_at_5"] is not None else float(exp_abstain == pred_abstain)
    crel = rec["citation_accuracy_relaxed"] if rec["citation_accuracy_relaxed"] is not None else float(exp_abstain == pred_abstain)
    rec["composite_score"] = round(0.25 * (r5 + crel + faith + corr), 4)
    return rec


def _mean(records: Sequence[dict[str, Any]], key: str) -> float:
    vals = [float(r[key]) for r in records if r.get(key) is not None]
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def aggregate_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {}
    ev_recs = [r for r in records if r.get("required_evidence_ids")]
    ver_recs = [r for r in records if r.get("type") in ("version_change", "version_same")]
    vcd_pool = ver_recs if ver_recs else [r for r in records if r.get("type") in ("direct", "multi_evidence")]
    vcd = version_conflict_detection(vcd_pool)
    af1 = abstention_f1([r for r in records if r.get("type") != "ambiguous"])
    fail_counts: dict[str, int] = defaultdict(int)
    for r in records:
        if r.get("failure_category"):
            fail_counts[str(r["failure_category"])] += 1
    token_usage = {}
    for key in ("llm_input_tokens", "llm_output_tokens"):
        values = [r[key] for r in records if r.get(key) is not None]
        token_usage[key] = sum(values) if values else None
    return {
        **token_usage,
        "num_queries": len(records), "num_errors": sum(1 for r in records if r.get("error")),
        **{k: _mean(ev_recs, k) for k in ("precision_at_3", "precision_at_4", "precision_at_5", "precision_at_8", "recall_at_3", "recall_at_4", "recall_at_5", "recall_at_8", "mrr", "ndcg_at_5", "citation_accuracy_exact", "citation_accuracy_relaxed", "citation_recall")},
        **{k: _mean(records, k) for k in ("version_routing_accuracy", "citation_precision", "stale_citation_rate", "faithfulness", "hallucination_rate", "answer_correctness")},
        "version_conflict_precision": round(vcd["precision"], 4), "version_conflict_recall": round(vcd["recall"], 4), "version_conflict_f1": round(vcd["f1"], 4),
        "abstention_precision": round(af1["precision"], 4), "abstention_recall": round(af1["recall"], 4), "abstention_f1": round(af1["f1"], 4),
        "failure_counts": dict(fail_counts), **operational_metrics(records),
    }


def write_csv(records: Sequence[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in records:
            writer.writerow({k: "; ".join(map(str, r[k])) if isinstance(r.get(k), list) else r.get(k, "") for k in CSV_FIELDS})


def write_metrics_table(summary: dict[str, Any], path: Path, legalbench: dict[str, Any] | None = None) -> None:
    modes = list(summary["modes"])
    mdata, meta = summary["modes"], summary["metadata"]
    pct = lambda v: f"{v * 100:.2f}%"
    f3 = lambda v: f"{v:.3f}"
    lines = [
        "# Compliance RAG Evaluation Metrics", "",
        f"- **Dataset:** `{meta['dataset']}` ({meta['num_questions']} questions)",
        f"- **Seed:** `{meta['seed']}` | **Top-k:** `{meta['top_k']}` | **Judge:** `{meta['judge_mode']}` | **Embeddings:** `{meta['embeddings_mode']}`",
    ]
    if meta.get("chat_model"):
        lines.append(f"- **Chat model:** `{meta['chat_model']}`")
    if meta.get("is_mock"):
        lines.append("- **Run mode:** `offline-mock`")
    lines += ["", "## 1. Internal Benchmark (3-Way Ablation)", "", "| " + " | ".join(["Metric"] + [m.replace("_", " ").title() for m in modes] + ["KP1 Target"]) + " |", "| " + " | ".join(["---"] + ["---:"] * (len(modes) + 1)) + " |"]
    for label, key, fmt, target in [
        ("Precision@4", "precision_at_4", pct, "—"), ("Recall@4", "recall_at_4", pct, "—"),
        ("Recall@5", "recall_at_5", pct, "—"), ("Recall@8", "recall_at_8", pct, "—"),
        ("MRR", "mrr", f3, "—"), ("nDCG@5", "ndcg_at_5", f3, "—"),
        ("Version Routing Accuracy", "version_routing_accuracy", pct, "> baseline"),
        ("Citation Accuracy (Exact)", "citation_accuracy_exact", pct, "—"),
        ("Citation Accuracy (Relaxed)", "citation_accuracy_relaxed", pct, ">= 80%"),
        ("Citation Precision", "citation_precision", pct, "—"), ("Citation Recall", "citation_recall", pct, "—"),
        ("Stale Citation Rate", "stale_citation_rate", pct, "0%"),
        ("Faithfulness", "faithfulness", f3, ">= 0.85"), ("Hallucination Rate", "hallucination_rate", f3, "<= 0.15"),
        ("Answer Correctness", "answer_correctness", f3, "—"),
        ("Version Conflict (P / R / F1)", "__vcd__", str, "R >= 70%"),
        ("Abstention F1", "abstention_f1", f3, "—"),
        ("Mean Latency (s)", "mean_latency_s", lambda v: f"{v:.3f}s", "—"),
        ("P95 Latency (s)", "p95_latency_s", lambda v: f"{v:.3f}s", "—"),
        ("Avg LLM Calls / Query", "avg_llm_calls", lambda v: f"{v:.2f}", "—"),
        ("Critic Retry Rate", "critic_retry_rate", pct, "—"),
    ]:
        vals = [f"{mdata[m]['version_conflict_precision']:.2f} / {mdata[m]['version_conflict_recall']:.2f} / {mdata[m]['version_conflict_f1']:.2f}" if key == "__vcd__" else fmt(mdata[m].get(key, 0.0)) for m in modes]
        lines.append("| " + " | ".join([label] + vals + [target]) + " |")
    lines += ["", "## 2. LegalBench-RAG-mini vs Published Baselines", "", "| System / Subset | Precision@4 | Recall@4 | Recall@8 | Notes |", "| --- | ---: | ---: | ---: | --- |"]
    for name, p4, r4, r8 in PUBLISHED_LEGALBENCH_BASELINES:
        lines.append(f"| Published Baseline — {name} | {pct(p4)} | {pct(r4)} | {pct(r8)} | arxiv:2408.10343 |")
    if legalbench and legalbench.get("metrics"):
        lm = legalbench["metrics"]
        note = "fixture" if legalbench.get("is_fixture") else f"{legalbench.get('num_queries', 0)} queries ({legalbench.get('embeddings', '')})"
        lines.append(f"| **Compliance RAG RetrieverAgent (PrivacyQA)** | **{pct(lm['span_precision_at_4'])}** | **{pct(lm['span_recall_at_4'])}** | **{pct(lm['span_recall_at_8'])}** | {note} |")
    else:
        lines.append("| Compliance RAG RetrieverAgent (PrivacyQA) | pending | pending | pending | Run `python -m eval.run_legalbench_rag` |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_failure_analysis(records: Sequence[dict[str, Any]], summary: dict[str, Any], path: Path, top_n: int = 10) -> None:
    modes = list(summary["modes"])
    focus = "full_agentic" if "full_agentic" in modes else (modes[-1] if modes else "")
    recs = [r for r in records if r.get("mode") == focus] if focus else list(records)
    pool = [r for r in recs if r.get("failure_category") or r.get("error")]
    worst = sorted(pool if len(pool) >= top_n else recs, key=lambda r: (float(r.get("composite_score", 1.0)), -len(str(r.get("error", "")))))[:top_n]
    counts: dict[str, int] = defaultdict(int)
    for r in recs:
        if r.get("failure_category"):
            counts[str(r["failure_category"])] += 1
    lines = ["# Failure Analysis & Limitations", "", f"- **Mode:** `{focus}` ({len(recs)} queries)", f"- **Dataset:** `{summary['metadata']['dataset']}`"]
    if summary["metadata"].get("is_mock"):
        lines.append("- **Run mode:** `offline-mock`")
    lines += ["", "| Category | Count | Share |", "| --- | ---: | ---: |"]
    for cat in ("Retrieval Failure", "Reasoning / Conflict Failure", "Hallucination / Citation Error", "False Refusal / Missed Abstention"):
        lines.append(f"| {cat} | {counts[cat]} | {counts[cat] / max(1, len(recs)) * 100:.1f}% |")
    lines += ["", f"## Top {len(worst)} Worst-Performing Queries", ""]
    for i, r in enumerate(worst, 1):
        lines += [
            f"### {i}. `{r['id']}` (`{r['type']}`) — {r['failure_category'] or r['error'] or 'Low Score'}",
            f"- **Question:** {r['question']}",
            f"- **Scores:** composite={r['composite_score']} | R@5={r['recall_at_5']} | CiteRel={r['citation_accuracy_relaxed']} | Faith={r['faithfulness']} | Corr={r['answer_correctness']}",
            f"- **Expected evidence:** `{r['required_evidence_ids']}` | **Retrieved:** `{r['retrieved_chunk_ids']}`",
            f"- **Expected:** {r['reference_answer']}",
            f"- **Actual:** {r['predicted_answer']}", "",
        ]
    lines += [
        "## Limitations",
        "- In-domain unanswerables overlap strongly with policy chunks, so threshold filtering alone is insufficient without Critic.",
        "- Many policy chunks lack clause numbers; both exact and relaxed citation accuracy are reported.",
        "- Same-day archive snapshots (e.g. YouTube Y1/Y2) require version ID or commit SHA rather than date alone.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_evaluation(
    modes: Sequence[str],
    dataset_path: str | Path = DEFAULT_DATASET,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    limit: int | None = None,
    seed: int = 42,
    top_k: int = 4,
    store_dir: str | Path | None = None,
    llm: BaseChatModel | None = None,
    embeddings: Embeddings | None = None,
    use_llm_judge: bool = False,
    offline_mock: bool = False,
    embeddings_mode: str = "auto",
    legalbench_summary_path: str | Path | None = DEFAULT_LEGALBENCH_SUMMARY,
) -> dict[str, Any]:
    random.seed(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = json.loads(Path(dataset_path).read_text(encoding="utf-8-sig")).get("questions", [])
    if limit and limit > 0:
        questions = questions[:limit]

    use_hash = offline_mock or embeddings_mode == "hash"
    emb_obj = embeddings if embeddings is not None else (_HashEmbeddings() if use_hash else get_embeddings())
    emb_label = model_label(emb_obj)

    sdir = Path(store_dir) if store_dir is not None else data_directory()
    use_temp = use_hash or not (sdir / "chunks.jsonl").exists()
    with (tempfile.TemporaryDirectory() if use_temp else nullcontext()) as tmp_dir:
        if use_temp:
            docs = list(ToSStore(storage_dir=sdir).chunks.values()) if (sdir / "chunks.jsonl").exists() else build_demo_documents()
            store = ToSStore(storage_dir=tmp_dir, embeddings=emb_obj)
            store.add_documents(docs)
        else:
            store = ToSStore(storage_dir=sdir, embeddings=emb_obj)

        base_llm = llm or (OfflineMockLLM() if offline_mock else get_llm())
        counting_llm = _CountingChatModel(inner=base_llm)
        judge_llm = _CountingChatModel(inner=base_llm) if (use_llm_judge and not offline_mock) else None
        retriever = RetrieverAgent(store=store, llm=counting_llm, embeddings=emb_obj)
        planner, answerer = PlannerAgent(llm=counting_llm), AnswerAgent(llm=counting_llm)
        graph = build_rag_graph(store=store, llm=counting_llm, top_k=top_k)

        all_recs: list[dict[str, Any]] = []
        mode_sums: dict[str, dict[str, Any]] = {}
        by_cat: dict[str, dict[str, dict[str, Any]]] = {}
        judge_cache: dict[tuple[str, str, tuple[str, ...]], dict[str, float]] = {}
        score_emb = None if use_hash else emb_obj
        for mode in modes:
            m_recs: list[dict[str, Any]] = []
            for idx, q in enumerate(questions, 1):
                run_out = run_single_query(mode, q, store, retriever, counting_llm, top_k, graph, planner, answerer)
                rec = score_query_record(mode, q, run_out, judge_llm, score_emb, judge_cache=judge_cache)
                m_recs.append(rec)
                cite_str = f"{rec['citation_accuracy_relaxed']:.2f}" if rec["citation_accuracy_relaxed"] is not None else "n/a"
                print(
                    f"[{mode} {idx}/{len(questions)}] {q.get('id', '')} "
                    f"({run_out['latency_s']:.1f}s, {run_out['llm_calls']} llm calls) "
                    f"R@5={rec['recall_at_5']} CiteRel={cite_str}",
                    flush=True,
                )
            all_recs.extend(m_recs)
            write_csv(all_recs, out_dir / "per_question.csv")
            mode_sums[mode] = aggregate_records(m_recs)
            groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in m_recs:
                groups[str(r["type"])].append(r)
            by_cat[mode] = {c: aggregate_records(g) for c, g in groups.items()}

    lb_sum = json.loads(Path(legalbench_summary_path).read_text(encoding="utf-8")) if (legalbench_summary_path and Path(legalbench_summary_path).is_file()) else None
    summary = {
        "metadata": {
            "dataset": str(dataset_path), "num_questions": len(questions), "seed": seed, "top_k": top_k,
            "judge_mode": "llm" if judge_llm else "heuristic", "embeddings_mode": emb_label,
            "chat_model": model_label(base_llm), **embedding_usage(emb_obj),
            "judge_calls": judge_llm.call_count if judge_llm else 0,
            "judge_input_tokens": judge_llm.input_tokens if judge_llm else None,
            "judge_output_tokens": judge_llm.output_tokens if judge_llm else None,
            "is_mock": bool(offline_mock), "timestamp": datetime.now(timezone.utc).isoformat(), "kp1_targets": KP1_TARGETS,
        },
        "modes": mode_sums,
        "by_category": by_cat,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(all_recs, out_dir / "per_question.csv")
    write_metrics_table(summary, out_dir / "metrics_table.md", legalbench=lb_sum)
    write_failure_analysis(all_recs, summary, out_dir / "failure_analysis.md")
    return summary


def rescore_from_csv(
    csv_path: str | Path,
    dataset_path: str | Path = DEFAULT_DATASET,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    seed: int = 42,
    top_k: int = 4,
    store_dir: str | Path | None = None,
    llm: BaseChatModel | None = None,
    embeddings: Embeddings | None = None,
    use_llm_judge: bool = False,
    offline_mock: bool = False,
    embeddings_mode: str = "auto",
    legalbench_summary_path: str | Path | None = DEFAULT_LEGALBENCH_SUMMARY,
) -> dict[str, Any]:
    """Re-grade saved predictions from per_question.csv without re-running RAG agents."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = {q["id"]: q for q in json.loads(Path(dataset_path).read_text(encoding="utf-8-sig")).get("questions", [])}
    with Path(csv_path).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    store = ToSStore(storage_dir=store_dir if store_dir is not None else data_directory())
    docs_iter = store.chunks.values() if store.chunks else build_demo_documents()
    chunk_map: dict[str, dict[str, Any]] = {}
    for doc in docs_iter:
        m = doc.metadata
        cid = m.get("chunk_id", doc.id or "")
        chunk_map[cid] = {
            "chunk_id": cid, "doc_id": m.get("doc_id", ""), "company": m.get("company", ""),
            "document": m.get("document", ""), "version": m.get("version", ""),
            "is_latest": m.get("is_latest", True), "clause": m.get("clause", ""),
            "heading_path": m.get("heading_path", ""), "text": m.get("raw_text", doc.page_content),
        }

    use_hash = offline_mock or embeddings_mode == "hash"
    emb_obj = embeddings if embeddings is not None else (_HashEmbeddings() if use_hash else get_embeddings())
    emb_label = model_label(emb_obj)

    judge_model = (llm or get_llm()) if (use_llm_judge and not offline_mock) else None
    judge_llm = _CountingChatModel(inner=judge_model) if judge_model else None
    score_emb = None if use_hash else emb_obj
    judge_cache: dict[tuple[str, str, tuple[str, ...]], dict[str, float]] = {}

    by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_mode[row["mode"]].append(row)

    all_recs: list[dict[str, Any]] = []
    mode_sums: dict[str, dict[str, Any]] = {}
    by_cat: dict[str, dict[str, dict[str, Any]]] = {}
    for mode, m_rows in by_mode.items():
        m_recs: list[dict[str, Any]] = []
        for idx, row in enumerate(m_rows, 1):
            q = questions[row["id"]]
            cids = [c.strip() for c in (row.get("retrieved_chunk_ids") or "").split(";") if c.strip()]
            out = {
                "answer": row.get("predicted_answer", ""),
                "sources": [chunk_map[c] for c in cids if c in chunk_map],
                "critic_decision": row.get("critic_decision", "n/a"),
                "version_relation": row.get("version_relation", "none"),
                "attempts": int(float(row.get("attempts") or 1)),
                "retried": str(row.get("retried", "")).lower() == "true",
                "latency_s": float(row.get("latency_s") or 0.0),
                "llm_calls": int(float(row.get("llm_calls") or 0)),
                "error": row.get("error", ""),
                "critic_trace": json.loads(row.get("critic_trace") or "[]"),
                "llm_input_tokens": int(row["llm_input_tokens"]) if row.get("llm_input_tokens") else None,
                "llm_output_tokens": int(row["llm_output_tokens"]) if row.get("llm_output_tokens") else None,
            }
            rec = score_query_record(mode, q, out, judge_llm, score_emb, judge_cache=judge_cache)
            m_recs.append(rec)
            print(
                f"[rescore {mode} {idx}/{len(m_rows)}] {q.get('id', '')} "
                f"Faith={rec['faithfulness']:.2f} CitePrec={rec['citation_precision']:.2f}",
                flush=True,
            )
        all_recs.extend(m_recs)
        mode_sums[mode] = aggregate_records(m_recs)
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in m_recs:
            groups[str(r["type"])].append(r)
        by_cat[mode] = {c: aggregate_records(g) for c, g in groups.items()}

    lb_sum = json.loads(Path(legalbench_summary_path).read_text(encoding="utf-8")) if (legalbench_summary_path and Path(legalbench_summary_path).is_file()) else None
    summary = {
        "metadata": {
            "dataset": str(dataset_path), "num_questions": len(next(iter(by_mode.values()), [])),
            "seed": seed, "top_k": top_k, "judge_mode": "llm" if judge_llm else "heuristic",
            "embeddings_mode": emb_label, "is_mock": bool(offline_mock), **embedding_usage(emb_obj),
            "judge_model": model_label(judge_model) if judge_model else None,
            "judge_calls": judge_llm.call_count if judge_llm else 0,
            "judge_input_tokens": judge_llm.input_tokens if judge_llm else None,
            "judge_output_tokens": judge_llm.output_tokens if judge_llm else None,
            "timestamp": datetime.now(timezone.utc).isoformat(), "kp1_targets": KP1_TARGETS,
        },
        "modes": mode_sums,
        "by_category": by_cat,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(all_recs, out_dir / "per_question.csv")
    write_metrics_table(summary, out_dir / "metrics_table.md", legalbench=lb_sum)
    write_failure_analysis(all_recs, summary, out_dir / "failure_analysis.md")
    return summary


def main() -> None:
    load_project_env()
    p = argparse.ArgumentParser(description="Run 3-way Compliance RAG evaluation")
    p.add_argument("--modes", nargs="+", default=["baseline", "no_critic", "full_agentic"], choices=["baseline", "no_critic", "full_agentic"])
    p.add_argument("--dataset", default=str(DEFAULT_DATASET))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--store-dir", default=str(data_directory()))
    p.add_argument("--use-llm-judge", action="store_true")
    p.add_argument("--offline-mock", action="store_true")
    p.add_argument("--embeddings", choices=["auto", "hash"], default="auto")
    p.add_argument("--legalbench-summary", default=str(DEFAULT_LEGALBENCH_SUMMARY))
    p.add_argument("--rescore-csv", default=None, help="Re-score saved per_question.csv without re-running agents")
    args = p.parse_args()

    if args.rescore_csv:
        summary = rescore_from_csv(
            csv_path=args.rescore_csv, dataset_path=args.dataset, output_dir=args.output_dir,
            seed=args.seed, top_k=args.top_k, store_dir=args.store_dir,
            use_llm_judge=args.use_llm_judge, offline_mock=args.offline_mock,
            embeddings_mode=args.embeddings, legalbench_summary_path=args.legalbench_summary,
        )
    else:
        summary = run_evaluation(
            modes=args.modes, dataset_path=args.dataset, output_dir=args.output_dir,
            limit=args.limit, seed=args.seed, top_k=args.top_k, store_dir=args.store_dir,
            use_llm_judge=args.use_llm_judge, offline_mock=args.offline_mock,
            embeddings_mode=args.embeddings, legalbench_summary_path=args.legalbench_summary,
        )
    print(f"Wrote artifacts to {args.output_dir}")
    for mode, s in summary["modes"].items():
        print(f"  [{mode}] n={s['num_queries']} R@5={s['recall_at_5']:.3f} CiteRel={s['citation_accuracy_relaxed']:.3f} Faith={s['faithfulness']:.3f} VCD_R={s['version_conflict_recall']:.3f} AbstF1={s['abstention_f1']:.3f} Lat={s['mean_latency_s']:.3f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        detail = provider_error_detail(exc)
        if detail:
            raise SystemExit(detail) from None
        raise
