"""Unit tests for eval/metrics.py."""
from __future__ import annotations

import math
import unittest
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_core.messages import BaseMessage

from eval.metrics import (
    abstention_f1,
    answer_correctness,
    chunk_span_matches_gold,
    citation_accuracy,
    citation_precision,
    citation_recall,
    classify_failure,
    decompose_claims,
    detects_abstention,
    detects_version_change,
    faithfulness,
    hallucination_rate,
    hit_matches_evidence_id,
    judge_all_metrics,
    mrr,
    ndcg_at_k,
    normalize_version_tag,
    operational_metrics,
    parse_citations,
    precision_at_k,
    recall_at_k,
    span_precision_at_k,
    span_recall_at_k,
    stale_citation_rate,
    version_conflict_detection,
    version_routing_accuracy,
)


class MockJudgeLLM(SimpleChatModel):
    replies: list[str]
    cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "mock_judge"

    def _call(self, messages: list[BaseMessage], stop: list[str] | None = None, **kwargs: Any) -> str:
        out = self.replies[min(self.cursor, len(self.replies) - 1)]
        self.cursor += 1
        return out


class FixedEmbeddings(Embeddings):
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.vectors.get(t, [1.0, 0.0]) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.vectors.get(text, [1.0, 0.0])


def _chunk(company: str, version: str, clause: str, hp: str, is_latest: bool, text: str) -> dict[str, Any]:
    return {"chunk_id": f"{company.lower()}@{version}::{clause}", "company": company, "document": "Community Guidelines", "version": version, "clause": clause, "heading_path": hp, "is_latest": is_latest, "text": text}


class TestRetrievalMetrics(unittest.TestCase):
    def test_evidence_matching_and_ranking(self) -> None:
        r2_rule2 = _chunk("Reddit", "2026-11-06_R2_735fc4b", "Rule 2", "Reddit > Rules > Rule 2", True, "Abide.")
        r2_spam = _chunk("Reddit", "2026-11-06_R2_735fc4b", "Rule 2", "Reddit > Rule 2 Clarification: Spam", True, "Spam.")
        r1_rule2 = _chunk("Reddit", "2025-10-23_R1_aadf0e1", "Rule 2", "Reddit > Rules > Rule 2", False, "Old.")
        self.assertEqual(normalize_version_tag("2023-06-02T0635_Y1_d6ddd00"), "Y1")
        self.assertTrue(hit_matches_evidence_id(r2_rule2, "R2_rule2", relaxed=False))
        self.assertFalse(hit_matches_evidence_id(r2_spam, "R2_rule2", relaxed=False))
        self.assertTrue(hit_matches_evidence_id(r2_spam, "R2_rule2", relaxed=True))
        self.assertFalse(hit_matches_evidence_id(r1_rule2, "R2_rule2", relaxed=True))

        c1 = _chunk("Reddit", "2026-11-06_R2_735fc4b", "Rule 6", "Reddit > Rules > Rule 6", True, "Label.")
        c2 = _chunk("Reddit", "2026-11-06_R2_735fc4b", "Rule 5", "Reddit > Rules > Rule 5", True, "Name.")
        c3 = _chunk("Reddit", "2026-11-06_R2_735fc4b", "Rule 5", "Reddit > Rule 5 Clarification: Impersonation", True, "Fan.")
        c4 = _chunk("Reddit", "2025-10-23_R1_aadf0e1", "Rule 5", "Reddit > Rules > Rule 5", False, "Old.")
        ret, req = [c1, c2, c3, c4], ["R2_rule5", "R2_impersonation"]
        self.assertAlmostEqual(precision_at_k(ret, req, 3), 2 / 3)
        self.assertAlmostEqual(recall_at_k(ret, req, 2), 0.5)
        self.assertAlmostEqual(recall_at_k(ret, req, 3), 1.0)
        self.assertAlmostEqual(mrr(ret, req), 0.5)
        self.assertAlmostEqual(ndcg_at_k(ret, req, 5), ((1 / math.log2(3)) + (1 / math.log2(4))) / ((1 / math.log2(2)) + (1 / math.log2(3))))
        self.assertLessEqual(ndcg_at_k([c2, c2, c3], req, 3), 1.0)
        self.assertEqual(precision_at_k([], req, 4), 0.0)
        self.assertEqual(recall_at_k(ret, [], 4), 0.0)

    def test_spans_and_version_routing(self) -> None:
        gold = [{"file_path": "p/a.txt", "char_start": 100, "char_end": 200}, {"file_path": "p/a.txt", "char_start": 200, "char_end": 250}]
        ret = [
            {"file_path": "p/a.txt", "char_start": 150, "char_end": 260},
            {"file_path": "p/a.txt", "char_start": 220, "char_end": 300},
            {"file_path": "p/b.txt", "char_start": 100, "char_end": 200},
        ]
        self.assertAlmostEqual(span_precision_at_k(ret, gold, 2), 100 / 150)
        self.assertAlmostEqual(span_recall_at_k(ret, gold, 2), 100 / 150)
        self.assertAlmostEqual(span_precision_at_k(ret, gold, 3), 100 / 250)
        self.assertTrue(chunk_span_matches_gold(ret[0], gold))
        self.assertFalse(chunk_span_matches_gold(ret[2], gold))
        self.assertAlmostEqual(version_routing_accuracy([{"is_latest": True}, {"is_latest": False}, {"is_current": True}, {"is_latest": True}]), 0.75)


class TestCitationAndGenerationMetrics(unittest.TestCase):
    def test_citations(self) -> None:
        s1 = _chunk("Reddit", "2026-11-06_R2_735fc4b", "Rule 5", "Reddit > Rules > Rule 5", True, "You don't have to use your real name on Reddit.")
        s2 = _chunk("Reddit", "2026-11-06_R2_735fc4b", "Rule 5", "Reddit > Rule 5 Clarification: Impersonation", True, "Deceptive impersonation is prohibited.")
        s3 = _chunk("Reddit", "2025-10-23_R1_aadf0e1", "Rule 5", "Reddit > Rules > Rule 5", False, "Old rule 5.")
        ans = "Имя не обязательно [1], запрещён обман [2]. Ранее тоже [3]."
        self.assertEqual(len(parse_citations(ans, [s1, s2, s3])), 3)
        self.assertEqual([c["ref_index"] for c in parse_citations("Facts [1, 2] and [1-3].", [s1, s2, s3])], [1, 2, 3])
        self.assertEqual(parse_citations("См. (Reddit Community Guidelines, version R2, Rule 5).")[0]["version"], "R2")
        self.assertAlmostEqual(citation_accuracy(ans, [s1, s2, s3], ["R2_rule5", "R2_impersonation"])["exact"], 2 / 3)
        self.assertAlmostEqual(citation_recall(ans, [s1, s2, s3], ["R2_rule5", "R2_impersonation"]), 1.0)
        self.assertAlmostEqual(stale_citation_rate(ans, [s1, s2, s3]), 1 / 3)

        sp = _chunk("Reddit", "2026-11-06_R2_735fc4b", "Rule 2", "Reddit > Rule 2 Clarification: Spam", True, "Spam is repeated unwanted actions automated or manual.")
        claim_ans = "Spam covers automated and manual repeated actions [1]. Fines are 500 dollars [1]."
        self.assertAlmostEqual(citation_precision(claim_ans, [sp]), 0.5)
        batch_judge = MockJudgeLLM(replies=['{"supported": [true, false]}'])
        self.assertAlmostEqual(citation_precision(claim_ans, [sp], llm=batch_judge), 0.5)
        self.assertEqual(batch_judge.cursor, 1)

        unified_judge = MockJudgeLLM(
            replies=['{"claims": [{"claim": "a", "supported": true}, {"claim": "b", "supported": false}], "citations_supported": [true, false], "correctness": 0.6}']
        )
        emb = FixedEmbeddings({claim_ans: [1.0, 0.0], "ref": [0.8, 0.6]})
        res = judge_all_metrics(claim_ans, "ref", [sp], llm=unified_judge, embeddings=emb)
        self.assertEqual(unified_judge.cursor, 1)
        self.assertAlmostEqual(res["faithfulness"], 0.5)
        self.assertAlmostEqual(res["citation_precision"], 0.5)
        self.assertAlmostEqual(res["answer_correctness"], 0.7)

    def test_generation_agentic_and_taxonomy(self) -> None:
        ctx = ["You don't have to use your real name to use Reddit. Deceptive impersonation is prohibited."]
        self.assertAlmostEqual(faithfulness("You don't have to use your real name to use Reddit [1].", ctx), 1.0)
        self.assertAlmostEqual(hallucination_rate(0.5), 0.5)
        judge = MockJudgeLLM(replies=['{"claims": [{"claim": "a", "supported": true}, {"claim": "b", "supported": false}]}'])
        self.assertAlmostEqual(faithfulness("a. b.", ctx, llm=judge), 0.5)
        self.assertEqual(len(decompose_claims("Первое предложение длинное. Второе предложение тоже длинное.")), 2)

        emb = FixedEmbeddings({"pred": [1.0, 0.0], "ref": [0.8, 0.6]})
        self.assertAlmostEqual(answer_correctness("pred", "ref", embeddings=emb), 0.8)
        self.assertAlmostEqual(answer_correctness("pred", "ref", embeddings=emb, llm=MockJudgeLLM(replies=['{"score": 0.6}'])), 0.7)
        self.assertAlmostEqual(answer_correctness("псевдоним допустим на Reddit", "на Reddit допустим псевдоним"), 1.0)

        self.assertTrue(detects_version_change("В Y2 элемент про США удалён."))
        self.assertFalse(detects_version_change("Текст правила совпадает."))
        self.assertAlmostEqual(version_conflict_detection([{"expected_change": True, "predicted_change": True}, {"expected_change": True, "predicted_change": False}])["recall"], 0.5)
        self.assertTrue(detects_abstention("Конкретный срок отсутствует в материалах."))
        self.assertAlmostEqual(abstention_f1([{"expected_abstain": True, "predicted_abstain": True}, {"expected_abstain": False, "predicted_abstain": True}])["f1"], 2 / 3)
        ops = operational_metrics([{"latency_s": 1.0, "llm_calls": 2, "attempts": 1}, {"latency_s": 3.0, "llm_calls": 4, "attempts": 2}])
        self.assertAlmostEqual(ops["mean_latency_s"], 2.0)
        self.assertAlmostEqual(ops["critic_retry_rate"], 0.5)

        self.assertEqual(classify_failure({"type": "unanswerable", "expected_abstain": True, "predicted_abstain": False}), "False Refusal / Missed Abstention")
        self.assertEqual(classify_failure({"type": "direct", "required_evidence_ids": ["R2_spam"], "recall_at_5": 0.0}), "Retrieval Failure")
        self.assertEqual(classify_failure({"type": "version_change", "required_evidence_ids": ["Y1_elections"], "recall_at_5": 1.0, "predicted_change": False}), "Reasoning / Conflict Failure")
        self.assertEqual(classify_failure({"type": "direct", "required_evidence_ids": ["R2_rule5"], "recall_at_5": 1.0, "faithfulness": 0.4}), "Hallucination / Citation Error")
        self.assertIsNone(classify_failure({"type": "direct", "required_evidence_ids": ["R2_rule5"], "recall_at_5": 1.0, "faithfulness": 0.95, "citation_accuracy_relaxed": 1.0, "answer_correctness": 0.8}))
        self.assertEqual(classify_failure({"type": "version_change", "required_evidence_ids": ["Y1_elections"], "recall_at_5": 1.0, "stale_citation_rate": None, "predicted_change": False}), "Reasoning / Conflict Failure")
        self.assertIsNone(classify_failure({"type": "version_same", "required_evidence_ids": ["R1_rule5"], "recall_at_5": None, "recall_at_4": None, "stale_citation_rate": None}))

    def test_orphan_think_and_citation_and_version_change_regressions(self) -> None:
        from compliance_rag.llm import strip_thinking

        self.assertEqual(strip_thinking("Okay, let me check...\n</think>\nОтвет [1]."), "Ответ [1].")
        self.assertEqual(strip_thinking("<think>thought</think>Final [1]."), "Final [1].")
        parsed = parse_citations("Нет (which seems to refer to a version or timeframe) [1].", [_chunk("Reddit", "2026-11-06_R2_735fc4b", "Rule 5", "Reddit > Rules > Rule 5", True, "Real name optional.")])
        self.assertEqual([c["raw"] for c in parsed], ["[1]"])
        self.assertFalse(detects_version_change("Изменения отсутствуют.", version_relation="same"))
        self.assertFalse(detects_version_change("Добавление ограничений к аккаунту и обращение к модераторам."))
        self.assertTrue(detects_version_change("По сравнению с R1, в R2 уточнены правила API."))

        ru_emb = FixedEmbeddings({
            "Псевдоним разрешён на Reddit": [0.9, 0.435],
            "You do not have to use your real name on Reddit": [0.9, 0.435],
        })
        en_src = _chunk("Reddit", "2026-11-06_R2_735fc4b", "Rule 5", "Reddit > Rules > Rule 5", True, "You do not have to use your real name on Reddit")
        self.assertAlmostEqual(faithfulness("Псевдоним разрешён на Reddit [1]", [en_src["text"]], embeddings=ru_emb), 1.0)
        self.assertAlmostEqual(citation_precision("Псевдоним разрешён на Reddit [1]", [en_src], embeddings=ru_emb), 1.0)


if __name__ == "__main__":
    unittest.main()
