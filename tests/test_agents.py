"""Unit and offline integration tests for agents, calibration, evaluation, and LegalBench-RAG."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_core.messages import BaseMessage

from compliance_rag.critic_agent import CriticAgent
from compliance_rag.data_agent import build_demo_documents
from compliance_rag.planner_agent import PlannerAgent
from compliance_rag.retriever_agent import RetrieverAgent
from compliance_rag.retriever_agent.calibrate import (
    _HashEmbeddings,
    load_calibrated_threshold,
    load_calibration_questions,
    save_calibration_config,
    sweep_thresholds,
)
from eval.metrics import ISAACUS_ERROR_TAXONOMY
from eval.run_evaluation import OfflineMockLLM, rescore_from_csv, run_evaluation
from eval.run_legalbench_rag import align_chunk_to_raw_text, evaluate_privacyqa, make_synthetic_privacyqa_fixture


class ScriptedMockLLM(SimpleChatModel):
    replies: list[str]
    cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted_mock"

    def _call(self, messages: list[BaseMessage], stop: list[str] | None = None, **kwargs: Any) -> str:
        reply = self.replies[min(self.cursor, len(self.replies) - 1)]
        self.cursor += 1
        return reply


class TestAgentsAndEvaluation(unittest.TestCase):
    def test_planner_validation_and_cycles(self) -> None:
        planner = PlannerAgent(llm=ScriptedMockLLM(replies=["{}"]))
        ok, err = planner._validate_plan({"sub_queries": [{"id": "q1", "text": "R1", "type": "lookup", "depends_on": []}, {"id": "q2", "text": "Cmp", "type": "synthesis", "depends_on": ["q1"]}]})
        self.assertTrue(ok)
        self.assertIsNone(err)
        self.assertFalse(planner._validate_plan({"sub_queries": [{"id": "s1", "text": "Cmp", "type": "synthesis", "depends_on": []}]})[0])
        self.assertIsNone(planner._topo_sort([{"id": "a", "text": "A", "type": "lookup", "depends_on": ["b"]}, {"id": "b", "text": "B", "type": "lookup", "depends_on": ["a"]}]))
        steps, mode = PlannerAgent(llm=ScriptedMockLLM(replies=["bad json"])).plan_with_mode("Что изменилось между R1 и R2?")
        self.assertEqual((mode, len(steps)), ("all", 1))

    def test_version_router_and_critic_guards(self) -> None:
        emb = _HashEmbeddings()
        retriever = RetrieverAgent(chunks=build_demo_documents(), llm=ScriptedMockLLM(replies=["latest"]), embeddings=emb)
        self.assertEqual(retriever.route("What changed between R1 and R2?"), "all")
        self.assertEqual(retriever.route("What is the rule on pseudonyms?"), "latest")
        self.assertEqual(RetrieverAgent(chunks=build_demo_documents(), llm=ScriptedMockLLM(replies=["invalid"]), embeddings=emb).route("Rule on pseudonyms?"), "all")

        critic = CriticAgent(llm=ScriptedMockLLM(replies=['{"decision": "pass", "confirmed_evidence_ids": ["c1"], "version_relation": "changed_scope"}']))
        self.assertEqual(critic.evaluate("Any?", evidence=[]).decision, "insufficient")
        ev = [{"chunk_id": "c1", "company": "YouTube", "document": "CG", "version": "Y1", "clause": "Election Integrity", "heading_path": "Election Integrity", "page": -1, "text": "US included"}]
        # A proposed comparison needs support from both editions.
        incomplete = critic.evaluate("Compare Y1 and Y2", evidence=ev)
        self.assertEqual((incomplete.decision, incomplete.version_relation), ("search_more", "unknown"))
        self.assertIn("Y2", incomplete.follow_up_query)
        second = dict(ev[0], chunk_id="c2", version="Y2", text="Only Germany and Brazil")
        both = CriticAgent(llm=ScriptedMockLLM(replies=[
            '{"decision":"pass","confirmed_evidence_ids":["c1","c2"],"version_relation":"changed_scope"}'
        ])).evaluate("Compare Y1 and Y2", evidence=[*ev, second])
        self.assertEqual((both.decision, both.version_relation), ("pass", "changed_scope"))
        self.assertEqual(CriticAgent(llm=ScriptedMockLLM(replies=['{"decision": "search_more", "follow_up_query": "more"}'])).evaluate("Missing?", evidence=ev, search_exhausted=True).decision, "insufficient")

    def test_calibration_sweep_and_persistence(self) -> None:
        res = sweep_thresholds([0.75, 0.80, 0.85, 0.70, 0.65], [0.20, 0.30, 0.35, 0.40, 0.45])
        self.assertEqual(len(res["curve"]), 17)
        self.assertAlmostEqual(res["best_metrics"]["f1"], 1.0)
        ans_q, unans_q = load_calibration_questions("compliance_rag/critic_agent/benchmark.json")
        self.assertEqual((len(ans_q), len(unans_q)), (22, 5))
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "calibration_config.json"
            save_calibration_config(res["optimal_threshold"], metrics=res["best_metrics"], config_path=cfg)
            self.assertAlmostEqual(load_calibrated_threshold(cfg), res["optimal_threshold"])

    def test_legalbench_alignment_and_fixture(self) -> None:
        raw = "# Policy\n\n## 1. Data\nWe retain data for 90 days after deletion."
        s, e, _ = align_chunk_to_raw_text("We retain data for 90 days after deletion.", raw)
        self.assertEqual(raw[s:e], "We retain data for 90 days after deletion.")
        corpus, queries = make_synthetic_privacyqa_fixture()
        report = evaluate_privacyqa(corpus, queries, embeddings=_HashEmbeddings(), top_k=4, is_fixture=True, embeddings_label="hash_fallback")
        self.assertEqual(report["num_queries"], 3)
        self.assertGreater(report["metrics"]["span_recall_at_4"], 0.5)
        self.assertIn("Retrieval Failure", ISAACUS_ERROR_TAXONOMY)

    def test_three_way_evaluation_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "results"
            summary = run_evaluation(
                modes=["baseline", "no_critic", "full_agentic"],
                dataset_path="compliance_rag/critic_agent/benchmark.json",
                output_dir=out_dir, limit=6, seed=42, top_k=3,
                llm=OfflineMockLLM(), embeddings=_HashEmbeddings(),
                offline_mock=True, embeddings_mode="hash", legalbench_summary_path=None,
            )
            self.assertEqual(set(summary["modes"].keys()), {"baseline", "no_critic", "full_agentic"})
            for fname in ("summary.json", "per_question.csv", "metrics_table.md", "failure_analysis.md"):
                self.assertTrue((out_dir / fname).is_file())

            rescore_dir = Path(tmp) / "rescored"
            rescored = rescore_from_csv(
                csv_path=out_dir / "per_question.csv",
                dataset_path="compliance_rag/critic_agent/benchmark.json",
                output_dir=rescore_dir,
                embeddings=_HashEmbeddings(),
                offline_mock=True,
                embeddings_mode="hash",
                legalbench_summary_path=None,
            )
            self.assertEqual(set(rescored["modes"].keys()), {"baseline", "no_critic", "full_agentic"})
            self.assertEqual(rescored["modes"]["baseline"]["avg_llm_calls"], summary["modes"]["baseline"]["avg_llm_calls"])
            for fname in ("summary.json", "per_question.csv", "metrics_table.md", "failure_analysis.md"):
                self.assertTrue((rescore_dir / fname).is_file())


if __name__ == "__main__":
    unittest.main()
