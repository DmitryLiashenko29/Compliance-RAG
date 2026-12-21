"""Critic contract, policy guards, and integration with the graph and HTTP API."""
from __future__ import annotations

import json
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from compliance_rag.critic_agent import CriticAgent
from compliance_rag.critic_agent.benchmark_runner import evidence_index, load_benchmark, run_cases
from compliance_rag.graph import build_rag_graph


def hit(key="a", version="Y1", text="First rule"):
    return dict(chunk_id=key, company="Acme", document="Terms", version=version, text=text)


def part(step="q1", key="a"):
    return dict(step_id=step, fact="First rule", evidence_ids=[key])


def propose(**fields):
    return json.dumps({"decision": "pass", "confirmed_parts": [part()], **fields})


def model(*responses):
    return FakeListChatModel(responses=list(responses))


class CriticTests(unittest.TestCase):
    def test_bad_output_cannot_approve(self):
        for raw in ("", "[]", "bad", "{}", '{"decision":"pass"}', propose(decision="go"),
                    propose(confirmed_parts=[part("q9")]), propose(confirmed_parts=[part(key="missing")]),
                    propose(confirmed_evidence_ids=["b"]), propose(version_relation="bogus"),
                    propose(confirmed_parts=None), propose() + propose()):
            with self.subTest(raw=raw):
                result = CriticAgent(model(raw)).evaluate("Rule?", [hit(), hit("b")])
                self.assertEqual(result.decision, "insufficient")
                self.assertFalse(result.confirmed_evidence_ids)

    def test_empty_and_ambiguous_evidence_skips_model(self):
        for evidence in ([], [{}], [hit(text="  ")], [hit(), hit(text="Other rule")]):
            with self.subTest(evidence=evidence):
                self.assertEqual(CriticAgent().evaluate("Rule?", evidence).decision, "insufficient")

    def test_text_blocks_and_history(self):
        prompts = []

        def respond(prompt):
            prompts.append(prompt.messages[-1].content)
            return AIMessage(content=[{"type": "text", "text": "<think>ignore</think>" + propose()}])

        result = CriticAgent(RunnableLambda(respond)).evaluate(
            "А раньше?", [hit()], history=[{"role": "user", "content": "Условия Acme"}],
        )
        self.assertIn("Условия Acme", prompts[0])
        self.assertEqual(result.confirmed_evidence_ids, ["a"])

    def test_missing_part_and_exhaustion(self):
        steps = [{"id": "q1", "text": "refund"}, {"id": "q2", "text": "fee"}]
        critic = CriticAgent(model(propose()))
        for exhausted, decision in ((False, "search_more"), (True, "insufficient")):
            v = critic.evaluate("Both?", [hit()], steps, exhausted)
            self.assertEqual(v.decision, decision)
            self.assertEqual(v.missing_step_ids, ["q2"])
            self.assertEqual(v.follow_up_query, "" if exhausted else "fee")
            self.assertEqual(v.confirmed_evidence_ids, ["a"])

    def test_different_services_do_not_form_a_version_pair(self):
        critic = CriticAgent(model(propose(confirmed_parts=[part(), part(key="b")], version_relation="same")))
        v = critic.evaluate("Compare Y1 and Y2", [hit(), dict(hit("b", "Y2"), company="Other")])
        self.assertEqual(v.decision, "search_more")
        self.assertFalse(v.confirmed_evidence_ids)

    def test_missing_metadata_and_wrong_edition_cannot_support_partial_answer(self):
        for evidence in ([hit(version="")], [hit(version="R1")]):
            v = CriticAgent(model(propose(decision="insufficient"))).evaluate(
                "Условия по R2?", evidence, search_exhausted=True,
            )
            self.assertEqual(v.decision, "insufficient")
            self.assertFalse(v.confirmed_evidence_ids)
            self.assertFalse(v.confirmed_parts)

    def test_conflict_blocks_answer_and_requests_precedence(self):
        critic = CriticAgent(model(propose(version_relation="conflict", confirmed_parts=[part(), part(key="b")])))
        hits = [hit(text="Allowed"), hit("b", "Y2", "Forbidden")]
        first = critic.evaluate("Allowed?", hits)
        self.assertEqual(first.decision, "search_more")
        self.assertTrue(first.follow_up_query)
        last = critic.evaluate("Allowed?", hits, search_exhausted=True)
        self.assertEqual(last.decision, "insufficient")
        self.assertFalse(last.confirmed_evidence_ids)
        self.assertFalse(last.follow_up_query)

    def test_commit_and_version_match_exactly(self):
        sha = "0123456789" * 4
        critic = CriticAgent(model(propose()))
        self.assertEqual(critic.evaluate(sha, [dict(hit(), commit=sha)]).decision, "pass")
        self.assertEqual(critic.evaluate("Rule Y1?", [hit(version="Y10")]).decision, "search_more")
        self.assertEqual(critic.evaluate("Rule Y1?", [hit(version="2023-06-02T0635_Y1_d6ddd00")]).decision, "pass")

    def test_repeated_search_is_stopped(self):
        store = Mock()
        store.search.return_value = [hit()]
        llm = model('{"version_mode":"all","sub_queries":["Old Rules"]}',
                    '{"decision":"search_more","follow_up_query":" OLD   rules "}')
        result = build_rag_graph(store, llm).invoke({"question": "Compare versions"})
        self.assertEqual(store.search.call_count, 1)
        self.assertEqual(result["critic_decision"], "insufficient")
        self.assertEqual(result["follow_up_query"], "")

    def test_step_ids_survive_deduplication_and_retry(self):
        store = Mock()
        store.search.side_effect = [[hit()], [hit()], [hit("b", "Y2")]]
        llm = model('{"version_mode":"all","sub_queries":["old","new"]}',
                    propose(follow_up_query="missing Y2"),
                    propose(confirmed_parts=[part(), part("q2", "b")], version_relation="same"),
                    "Both [1][2].")
        out = build_rag_graph(store, llm).invoke({"question": "Compare editions", "company": "Acme"})
        self.assertEqual([x["step_ids"] for x in out["evidence"]], [["q1", "q2"], ["q2"]])
        self.assertEqual(store.search.call_args.kwargs["company"], "Acme")
        self.assertEqual([x["decision"] for x in out["critic_trace"]], ["search_more", "pass"])
        self.assertEqual(out["confirmed_evidence_ids"], ["a", "b"])
        self.assertEqual(out["answer"], "Both [1][2].")

    def test_api_clarification_has_no_citations(self):
        import app

        store = Mock()
        store.search.return_value = [hit()]
        query = "Уточните, какой снимок нужен?"
        llm = model(propose(decision="clarify", clarification_question=query))
        with patch.object(app, "_rag_graph", build_rag_graph(store, llm)), TestClient(app.app) as client:
            response = client.post("/api/ask", json={"question": "Какой пункт?"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["answer"], query)
        self.assertEqual(data["critic_trace"][0]["decision"], "clarify")
        self.assertEqual(data["sources"], [])
        self.assertFalse(data["confirmed_parts"])

    def test_fixed_inputs_are_exact_and_missing_ids_fail(self):
        bench = load_benchmark()
        hits = evidence_index(bench)
        self.assertIn("Rule 3", hits["R2_rule3"]["heading_path"])
        self.assertNotIn("Clarification", hits["R2_rule3"]["heading_path"])
        self.assertIn("API rules", hits["R1_site"]["text"])
        self.assertIn("Election Integrity", hits["Y2_elections"]["heading_path"])
        report = run_cases(bench, hits, CriticAgent(model("bad json")))
        self.assertEqual(report["count"], 12)
        self.assertEqual(report["false_blocks"], report["expected_pass"])
        del hits["R1_site"]
        with self.assertRaisesRegex(ValueError, "R1_site"):
            run_cases(bench, hits, CriticAgent())


if __name__ == "__main__":
    unittest.main()
