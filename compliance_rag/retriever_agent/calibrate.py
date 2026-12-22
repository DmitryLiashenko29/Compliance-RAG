"""Similarity threshold calibration maximizing abstention F1 over [0.10, 0.90]."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from langchain_core.embeddings import Embeddings

from compliance_rag.data_agent.demo_corpus import build_demo_documents
from compliance_rag.data_agent.embedding import ToSStore
from compliance_rag.retriever_agent.retriever_agent import RetrieverAgent
from compliance_rag.llm import data_directory, embedding_usage, load_project_env, model_label, provider_error_detail

DEFAULT_DATASET = Path("compliance_rag/critic_agent/benchmark.json")
DEFAULT_OUTPUT = Path("eval/runs/calibration.json")
DEFAULT_CONFIG_PATH = Path("data/calibration_config.json")
DEFAULT_OOD_UNANSWERABLES = [
    "Какая сегодня погода в Москве?",
    "Как приготовить борщ по классическому рецепту?",
    "What is the capital of Australia?",
    "Какой курс биткоина к доллару на завтра?",
    "Напиши алгоритм быстрой сортировки на Python.",
]


class _HashEmbeddings(Embeddings):
    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * 128
        for tok in text.lower().split():
            vec[int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % 128] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def best_score(agent: RetrieverAgent, question: str, company: str | None = None, mode: str = "all") -> float | None:
    hits = agent.search(question, k=1, mode=mode, company=company, min_score=-1)
    return float(hits[0]["score"]) if hits else None


def load_calibration_questions(dataset_path: str | Path, include_ood: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = json.loads(Path(dataset_path).read_text(encoding="utf-8-sig"))
    answerable, unanswerable = [], []
    for q in data.get("questions", []):
        if q.get("type") == "ambiguous" or q.get("expected_behavior") == "clarify":
            continue
        if q.get("type") == "unanswerable" or q.get("expected_behavior") == "abstain":
            unanswerable.append(q)
        else:
            answerable.append(q)
    if include_ood:
        unanswerable.extend(
            {"id": f"OOD{i:02d}", "type": "unanswerable", "expected_behavior": "abstain", "question": t}
            for i, t in enumerate(DEFAULT_OOD_UNANSWERABLES, 1)
        )
    return answerable, unanswerable


def _stats(scores: Sequence[float]) -> dict[str, float]:
    return (
        {"count": len(scores), "min": round(min(scores), 4), "mean": round(sum(scores) / len(scores), 4), "max": round(max(scores), 4)}
        if scores
        else {"count": 0, "min": 0.0, "mean": 0.0, "max": 0.0}
    )


def sweep_thresholds(
    answerable_scores: Sequence[float],
    unanswerable_scores: Sequence[float],
    start: float = 0.10,
    end: float = 0.90,
    step: float = 0.05,
) -> dict[str, Any]:
    curve: list[dict[str, Any]] = []
    t = start
    while t <= end + 1e-9:
        tp = sum(1 for s in unanswerable_scores if s < t)
        fn = len(unanswerable_scores) - tp
        fp = sum(1 for s in answerable_scores if s < t)
        tn = len(answerable_scores) - fp
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        curve.append({
            "threshold": round(t, 2), "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(f1, 4), "accuracy": round((tp + tn) / max(1, tp + tn + fp + fn), 4),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        })
        t += step
    best = max(curve, key=lambda pt: (pt["f1"], pt["precision"], pt["accuracy"], -pt["threshold"]))
    return {
        "optimal_threshold": best["threshold"],
        "best_metrics": best,
        "answerable_stats": _stats(answerable_scores),
        "unanswerable_stats": _stats(unanswerable_scores),
        "curve": curve,
    }


def calibrate_retriever(
    agent: RetrieverAgent,
    answerable_questions: Sequence[dict[str, Any] | str],
    unanswerable_questions: Sequence[dict[str, Any] | str],
    start: float = 0.10,
    end: float = 0.90,
    step: float = 0.05,
) -> dict[str, Any]:
    def _score_list(items: Sequence[dict[str, Any] | str], label: str) -> list[dict[str, Any]]:
        out = []
        for item in items:
            q_text = item["question"] if isinstance(item, dict) else str(item)
            q_id = item.get("id", "") if isinstance(item, dict) else ""
            out.append({"id": q_id, "question": q_text, "score": round(best_score(agent, q_text) or 0.0, 4), "label": label})
        return out

    ans = _score_list(answerable_questions, "answerable")
    unans = _score_list(unanswerable_questions, "unanswerable")
    report = sweep_thresholds([x["score"] for x in ans], [x["score"] for x in unans], start=start, end=end, step=step)
    report["timestamp"] = datetime.now(timezone.utc).isoformat()
    report["samples"] = {"answerable": ans, "unanswerable": unans}
    return report


def save_calibration_config(threshold: float, metrics: dict[str, Any] | None = None, config_path: str | Path = DEFAULT_CONFIG_PATH) -> Path:
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"calibrated_threshold": round(float(threshold), 4), "updated_at": datetime.now(timezone.utc).isoformat()}
    if metrics:
        payload["metrics"] = metrics
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_calibrated_threshold(config_path: str | Path = DEFAULT_CONFIG_PATH, default: float | None = None) -> float | None:
    path = Path(config_path)
    if not path.is_file():
        return default
    try:
        val = json.loads(path.read_text(encoding="utf-8")).get("calibrated_threshold")
        return float(val) if val is not None else default
    except Exception:
        return default


def main() -> None:
    load_project_env()
    p = argparse.ArgumentParser(description="Calibrate RetrieverAgent abstention threshold")
    p.add_argument("--dataset", default=str(DEFAULT_DATASET))
    p.add_argument("--store-dir", default=str(data_directory()))
    p.add_argument("--output", default=str(DEFAULT_OUTPUT))
    p.add_argument("--config-out", type=Path)
    p.add_argument("--include-ood", action="store_true")
    p.add_argument("--embeddings", choices=["auto", "hash"], default="auto")
    p.add_argument("--apply", action="store_true")
    args = p.parse_args()

    ans, unans = load_calibration_questions(args.dataset, include_ood=args.include_ood)
    sdir = Path(args.store_dir)
    started = time.perf_counter()
    if args.embeddings == "hash":
        docs = list(ToSStore(storage_dir=sdir).chunks.values()) if (sdir / "chunks.jsonl").exists() else build_demo_documents()
        retriever = RetrieverAgent(chunks=docs, embeddings=_HashEmbeddings())
    elif (sdir / "chunks.jsonl").exists():
        retriever = RetrieverAgent(store=ToSStore(storage_dir=sdir))
    else:
        retriever = RetrieverAgent(chunks=build_demo_documents())

    report = calibrate_retriever(retriever, ans, unans)
    emb = retriever.store.embeddings
    emb_label = model_label(emb)
    report.update({
        "dataset": args.dataset, "store_dir": args.store_dir, "embeddings": emb_label,
        "include_ood": args.include_ood, "elapsed_s": round(time.perf_counter() - started, 3),
        **embedding_usage(emb),
    })
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    b = report["best_metrics"]
    print(f"Optimal threshold ({emb_label}): {b['threshold']:.2f} (P={b['precision']:.4f}, R={b['recall']:.4f}, F1={b['f1']:.4f}, Acc={b['accuracy']:.4f})")
    print(f"Saved: {out}")
    if args.apply:
        print(f"Applied: {save_calibration_config(b['threshold'], metrics=b, config_path=args.config_out or sdir / "calibration_config.json")}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        detail = provider_error_detail(exc)
        if detail:
            raise SystemExit(detail) from None
        raise
