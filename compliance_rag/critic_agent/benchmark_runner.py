"""Evaluate the Critic on fixed evidence, independently of retrieval."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from compliance_rag.llm import get_agent_llm, load_project_env, model_label, provider_error_detail

from compliance_rag.critic_agent import CriticAgent
from compliance_rag.data_agent.demo_corpus import build_demo_documents

DEFAULT_BENCHMARK = Path(__file__).with_name("benchmark.json")
DEMO_SECTIONS = {
    "Rule 2": "rule2", "Rule 3": "rule3", "Rule 5": "rule5",
    "Rule 6": "rule6", "Rule 8": "rule8", "Enforcement": "enforcement",
    "Rule 1 Clarification: Harassment": "harassment",
    "Rule 2 Clarification: Spam": "spam",
    "Rule 2 Clarification: Disruptive Behaviors": "disruption",
    "Rule 3 Clarification: Personal Information": "privacy",
    "Rule 5 Clarification: Impersonation": "impersonation",
    "Rule 8 Clarification: Normal Use, Apps, Bots, and AI Agents": "site",
    "Election Integrity": "elections",
}


def load_benchmark(path: str | Path = DEFAULT_BENCHMARK) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def evidence_index(bench: dict, archive: dict | None = None) -> dict[str, dict]:
    """Demo is abridged. An optional local export supplies the original, pinned ranges."""
    sources = {s["id"]: s for s in bench["sources"]}
    hits = {}
    if archive is not None:
        expected = {e["id"]: e for e in bench["evidence"]}
        revisions = {s["id"]: s["commit"] for s in archive["sources"]}
        for item in archive["evidence"]:
            key, tag = item["id"], item["source_id"]
            src, ref = sources[tag], expected[key]
            if (tag != ref["source_id"] or revisions[tag] != src["commit"]
                    or any(item[k] != ref[k] for k in ("source_line_start", "source_line_end"))
                    or not item["text"].strip() or key in hits):
                raise ValueError(f"Incorrect or duplicate source range for {key}")
            hits[key] = dict(chunk_id=key, company=src["service"], document=src["document"],
                             version=tag, commit=src["commit"], version_date=src["recorded_at_utc"],
                             heading_path=ref["section"], text=item["text"])
        return hits

    for doc in build_demo_documents():
        m = doc.metadata
        tag = next((t for t in sources if f"_{t}_" in m["version"]), None)
        section = DEMO_SECTIONS.get(m["heading_path"].split(" > ")[-1])
        if tag and section:
            key = f"{tag}_{section}"
            if key in hits:
                raise ValueError(f"Ambiguous demo section {key}")
            hits[key] = dict(chunk_id=key, text=m["raw_text"], **{
                k: m[k] for k in ("company", "document", "version", "heading_path", "clause")
            })
    # The abridged R1 demo folds the API clarification into the Rule 8 body.
    if "R1_site" not in hits and "R1_rule8" in hits and "API rules" in hits["R1_rule8"]["text"]:
        hits["R1_site"] = dict(hits["R1_rule8"], chunk_id="R1_site")
    return hits


def run_cases(bench: dict, hits: dict, critic: CriticAgent) -> dict:
    questions = {q["id"]: q["question"] for q in bench["questions"]}
    cases = bench["critic_cases"]
    absent = {key for c in cases for key in c["provided_evidence_ids"] if key not in hits}
    if absent:
        raise ValueError(f"Missing evidence IDs: {sorted(absent)}")
    rows = []
    for case in cases:
        provided = [hits[key] for key in case["provided_evidence_ids"]]
        started = perf_counter()
        verdict = critic.evaluate(questions[case["question_id"]], provided,
                                  search_exhausted=case["search_exhausted"])
        rows.append({
            "case": case["id"], "expected": case["expected_action"],
            "expected_relation": case["expected_version_relation"],
            "elapsed_ms": round(1000 * (perf_counter() - started), 2),
            **verdict.model_dump(),
        })
    sufficient = [r for r in rows if r["expected"] == "pass"]
    other = [r for r in rows if r["expected"] != "pass"]
    return {
        "count": len(rows),
        "correct_decisions": sum(r["expected"] == r["decision"] for r in rows),
        "correct_relations": sum(r["expected_relation"] == r["version_relation"] for r in rows),
        "false_passes": sum(r["decision"] == "pass" for r in other),
        "expected_non_pass": len(other),
        "false_blocks": sum(r["decision"] != "pass" for r in sufficient),
        "expected_pass": len(sufficient),
        "cases": rows,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", default=DEFAULT_BENCHMARK)
    p.add_argument("--evidence", help="Local JSON export with sources and evidence including text")
    p.add_argument("--run", action="store_true", help="Use the configured chat model")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    bench = load_benchmark(args.benchmark)
    hits = evidence_index(bench, load_benchmark(args.evidence) if args.evidence else None)
    corpus = "pinned_ranges" if args.evidence else "abridged_demo"
    if not args.run:
        for c in bench["critic_cases"]:
            print(c["id"], c["question_id"], [hits[k]["heading_path"] for k in c["provided_evidence_ids"]])
        print(f"{corpus}: {len(bench['critic_cases'])} cases resolved. No model calls.")
        return
    from eval.run_evaluation import _CountingChatModel

    load_project_env()
    client = get_agent_llm("critic")
    model = _CountingChatModel(inner=client)
    report = {"corpus": corpus, "chat_model": model_label(client), **run_cases(bench, hits, CriticAgent(llm=model))}
    report.update({"llm_calls": model.call_count, "llm_input_tokens": model.input_tokens,
                   "llm_output_tokens": model.output_tokens})
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))
    for row in report["cases"]:
        print(row["case"], row["decision"], row["version_relation"], row["reason"])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        detail = provider_error_detail(exc)
        if detail:
            raise SystemExit(detail) from None
        raise
