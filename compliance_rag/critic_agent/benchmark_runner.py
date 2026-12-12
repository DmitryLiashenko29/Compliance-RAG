"""Benchmark helper for evaluating CriticAgent against critic_agent/benchmark.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from compliance_rag.critic_agent.critic_agent import CriticAgent
from compliance_rag.data_agent.demo_corpus import build_demo_documents

DEFAULT_BENCHMARK = Path(__file__).resolve().parent / "benchmark.json"


def load_benchmark(path: str | Path = DEFAULT_BENCHMARK) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _demo_evidence_index() -> dict[str, list[dict[str, Any]]]:
    """Map source_id prefixes (R1, R2, Y1, Y2) to built-in demo chunks for quick offline runs."""
    by_source: dict[str, list[dict[str, Any]]] = {}
    for d in build_demo_documents():
        m = d.metadata
        ver = m["version"]
        for tag in ("R1", "R2", "Y1", "Y2"):
            if f"_{tag}_" in ver:
                by_source.setdefault(tag, []).append(
                    {
                        "chunk_id": m["chunk_id"],
                        "company": m["company"],
                        "document": m["document"],
                        "version": ver,
                        "clause": m["clause"],
                        "heading_path": m["heading_path"],
                        "page": m["page"],
                        "text": m["raw_text"],
                    }
                )
    return by_source


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect or run CriticAgent on Agent_Critic/benchmark.json")
    p.add_argument("--benchmark", default=str(DEFAULT_BENCHMARK))
    p.add_argument("--run", action="store_true", help="Run local Qwen CriticAgent on the 12 critic_cases")
    args = p.parse_args()

    bench = load_benchmark(args.benchmark)
    questions = {q["id"]: q for q in bench.get("questions", [])}
    cases = bench.get("critic_cases", [])
    print(f"Loaded {len(questions)} benchmark questions and {len(cases)} critic cases from {args.benchmark}")

    if not args.run:
        for c in cases:
            q = questions.get(c["question_id"], {})
            print(f"  {c['id']} ({c['question_id']}): expected={c['expected_action']} | {q.get('question', '')}")
        return

    critic = CriticAgent()
    by_source = _demo_evidence_index()
    correct = 0
    for c in cases:
        q_text = questions[c["question_id"]]["question"]
        provided_hits: list[dict[str, Any]] = []
        for ev_id in c["provided_evidence_ids"]:
            src = ev_id.split("_", 1)[0]
            topic = ev_id.split("_", 1)[1].lower() if "_" in ev_id else ""
            matches = [h for h in by_source.get(src, []) if topic in h["heading_path"].lower() or topic in h["clause"].lower()]
            provided_hits.extend(matches or by_source.get(src, [])[:1])

        verdict = critic.evaluate(
            question=q_text,
            evidence=provided_hits,
            search_exhausted=bool(c["search_exhausted"]),
        )
        ok = verdict.decision == c["expected_action"]
        correct += int(ok)
        print(f"  {c['id']}: got={verdict.decision} expected={c['expected_action']} {'OK' if ok else 'DIFF'} — {verdict.reason}")
    print(f"\nCritic accuracy: {correct}/{len(cases)}")


if __name__ == "__main__":
    main()
