"""End-to-end unit & integration tests for all separated Compliance ToS RAG modules."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_core.messages import BaseMessage

from compliance_rag.answer_agent import AnswerAgent
from compliance_rag.critic_agent import CriticAgent
from compliance_rag.data_agent import (
    ChunkingConfig,
    DocumentAgent,
    DocumentPackageJSON,
    LegalChunker,
    ToSStore,
    build_demo_documents,
    estimate_tokens,
    html_to_markdown,
    load_markdown_string,
)
from compliance_rag.graph import build_rag_graph
from compliance_rag.llm import LLMConfigurationError, extract_json, get_llm, strip_thinking
from compliance_rag.planner_agent import PlannerAgent
from compliance_rag.retriever_agent import RetrieverAgent, baseline_rag


class CountingHashEmbeddings(Embeddings):
    """Fast deterministic local test embeddings that count embed_documents calls."""

    def __init__(self) -> None:
        self.doc_embed_calls = 0
        self.embedded_texts_count = 0

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * 64
        for token in text.lower().split():
            h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
            vec[h % 64] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_embed_calls += 1
        self.embedded_texts_count += len(texts)
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class ScriptedQwenMock(SimpleChatModel):
    """Simulates local Qwen3 responses (including <think> tags) across graph nodes."""

    replies: list[str]
    cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted_qwen_mock"

    def _call(self, messages: list[BaseMessage], stop: list[str] | None = None, **kwargs: Any) -> str:
        reply = self.replies[min(self.cursor, len(self.replies) - 1)]
        self.cursor += 1
        if '"confirmed_evidence_ids": ["$retrieved"]' in reply:
            ids = re.findall(r"^\[\d+\] id=(\S+) \|", str(messages[-1].content), re.MULTILINE)
            return reply.replace('["$retrieved"]', json.dumps(ids))
        return reply


class ComplianceRAGTests(unittest.TestCase):
    def test_api_configuration_requires_a_base_url_and_key(self) -> None:
        from compliance_rag.llm import chat_backend

        get_llm.cache_clear()
        self.addCleanup(get_llm.cache_clear)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(chat_backend(), "huggingface")

        with patch.dict(
            os.environ,
            {
                "LOCAL_LLM_BACKEND": "openai_compatible",
                "LLM_BASE_URL": "https://example.test/v1",
                "LOCAL_LLM_MODEL": "test/model",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(LLMConfigurationError, "LLM_API_KEY"):
                get_llm()
            os.environ["LLM_BASE_URL"] = "https://example.test/v1/chat/completions"
            os.environ["LLM_API_KEY"] = "fixture-only"
            with self.assertRaisesRegex(LLMConfigurationError, "базовый адрес"):
                get_llm()

    def test_qwen_thinking_and_json_extraction(self) -> None:
        raw = '<think>\nLet me check the versions...\n</think>\n```json\n{"version_mode": "all", "sub_queries": ["Rule 8 bots"]}\n```'
        self.assertEqual(
            extract_json(raw),
            {"version_mode": "all", "sub_queries": ["Rule 8 bots"]},
        )
        self.assertEqual(strip_thinking("<think>thought</think>Final answer [1]."), "Final answer [1].")

    def test_legal_chunker_tables_clauses_features_and_russian_tokens(self) -> None:
        # 1. Cyrillic UTF-8 token estimate should exceed ASCII char//4 estimate
        ru_text = "Пользователь обязан соблюдать правила конфиденциальности."
        self.assertGreater(estimate_tokens(ru_text), len(ru_text) // 4)

        # 2. HTML -> Markdown conversion preserves headings and tables
        html = (
            "<html><body><nav>Skip me</nav><h1>Acme Policy</h1>"
            "<h2>1. Definitions</h2><p>\"Service\" means the Acme cloud platform. See Section 2.1.</p>"
            "<h2>2.1 Plans</h2><table><tr><th>Plan</th><th>Refund</th></tr>"
            "<tr><td>Pro</td><td>14 days</td></tr></table></body></html>"
        )
        md = html_to_markdown(html)
        self.assertNotIn("Skip me", md)
        self.assertIn("# Acme Policy", md)
        self.assertIn("| Plan | Refund |", md)

        # 3. Plain-text unmarked clause promotion + features + table header repetition + dedup
        plain_tos = (
            "ARTICLE I. DEFINITIONS\n"
            '"Personal Data" means any information identifying a person. See Section 4.2 for refunds.\n\n'
            "4.2 Refunds. Customers may request a full refund within 14 days (a) by email or (b) in-app.\n\n"
            "4.2 Refunds. Customers may request a full refund within 14 days (a) by email or (b) in-app.\n\n"
            "## 4.3 Pricing Table\n"
            "| Tier | Fee | Retention |\n"
            "| --- | --- | --- |\n"
            + "\n".join(f"| Plan {i} | ${i * 10} | {i * 30} days retention policy |" for i in range(1, 25))
        )
        loaded = load_markdown_string(plain_tos, source="acme.txt")
        chunker = LegalChunker(ChunkingConfig(max_tokens=120, min_tokens=20, overlap_tokens=20, deduplicate=True))
        chunks, stats = chunker.chunk_with_stats(loaded.sections, doc_id="acme/tos@v1")

        self.assertGreaterEqual(len(chunks), 3)
        self.assertGreaterEqual(stats.deduplicated_chunks, 1)

        # First chunk extracts defined term & cross-reference
        self.assertIn("Personal Data", chunks[0].defined_terms)
        self.assertIn("Section 4.2", chunks[0].cross_references)
        self.assertEqual(chunks[0].content_type, "definition")
        self.assertTrue(chunks[0].keywords)
        self.assertIsNotNone(chunks[0].line_start)

        # Plain-text "4.2 Refunds." promoted to clause "4.2" with subclauses (a), (b)
        refund_chunks = [c for c in chunks if c.clause == "4.2"]
        self.assertEqual(len(refund_chunks), 1)
        self.assertIn("(a)", refund_chunks[0].subclauses)
        self.assertIn("(b)", refund_chunks[0].subclauses)

        # Oversized table split repeats header row on continuation chunks
        table_chunks = [c for c in chunks if c.has_table]
        self.assertGreaterEqual(len(table_chunks), 2)
        for tc in table_chunks:
            self.assertIn("| Tier | Fee | Retention |", tc.text)

        # Neighbor links valid
        self.assertIsNone(chunks[0].prev_chunk_id)
        self.assertEqual(chunks[0].next_chunk_id, chunks[1].chunk_id)
        self.assertEqual(chunks[1].prev_chunk_id, chunks[0].chunk_id)
        self.assertIsNone(chunks[-1].next_chunk_id)

    def test_document_agent_json_handoff_cache_and_vector_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tos_file = tmp_path / "acme_terms.md"
            tos_file.write_text(
                "# Acme Terms\n\n## 1. Accounts\nUsers must be at least 18 years old.\n\n"
                "## 2. Refunds\nFull refunds are provided within 14 days of purchase.\n",
                encoding="utf-8",
            )

            doc_agent = DocumentAgent(output_dir=tmp_path / "processed")
            pkg1, json_path = doc_agent.process_file_to_json(
                tos_file, company="Acme", doc_name="Terms of Service", version="2026-v1"
            )
            self.assertTrue(json_path.is_file())
            self.assertTrue((tmp_path / "processed" / "manifest.json").is_file())
            self.assertEqual(pkg1.schema_version, "1.0")
            self.assertGreaterEqual(len(pkg1.chunks), 2)

            # Second call hits content-hash cache cleanly
            pkg2, json_path2 = doc_agent.process_file_to_json(
                tos_file, company="Acme", doc_name="Terms of Service", version="2026-v1"
            )
            self.assertEqual(json_path, json_path2)
            self.assertEqual(pkg1.document.content_hash, pkg2.document.content_hash)

            # Downstream ToSStore ingests JSON directly and reuses vectors on re-ingest
            emb = CountingHashEmbeddings()
            store = ToSStore(storage_dir=tmp_path / "store", embeddings=emb)
            res1 = store.ingest_json(json_path)
            self.assertEqual(res1["embedded_chunks"], len(pkg1.chunks))
            self.assertEqual(res1["reused_vectors"], 0)
            calls_after_first = emb.doc_embed_calls

            res2 = store.ingest_json(json_path)
            self.assertEqual(res2["embedded_chunks"], 0)
            self.assertEqual(res2["reused_vectors"], len(pkg1.chunks))
            self.assertEqual(emb.doc_embed_calls, calls_after_first)

            # RetrieverAgent.from_json loads directly from DocumentAgent's JSON file
            retriever = RetrieverAgent.from_json(json_path, embeddings=CountingHashEmbeddings())
            hits = retriever.search("14 days refund", k=2, company="Acme", mode="latest")
            self.assertTrue(hits)
            self.assertEqual(hits[0]["clause"], "2")

    def test_failed_indexing_keeps_the_last_successful_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docs = Path(tmp) / "processed"
            store = ToSStore(Path(tmp) / "store", embeddings=CountingHashEmbeddings())
            agent = DocumentAgent(docs, use_llm=False, compute_embeddings=False)
            first, _ = agent.process_text_to_json("Возврат в течение 14 дней.", "Тест", "Правила", version="v1")
            second, _ = agent.process_text_to_json("Возврат в течение 30 дней.", "Тест", "Правила", version="v2")
            store.add_package(first)
            original_list = store.list_documents()
            original_chunks = store.chunks_path.read_bytes()
            original_vectors = store.vectors_path.read_bytes()

            with patch.object(CountingHashEmbeddings, "embed_documents", side_effect=RuntimeError("indexing failed")):
                with self.assertRaisesRegex(RuntimeError, "indexing failed"):
                    store.add_package(second)

            self.assertEqual(store.list_documents(), original_list)
            self.assertEqual(store.chunks_path.read_bytes(), original_chunks)
            self.assertEqual(store.vectors_path.read_bytes(), original_vectors)
            retry = store.add_package(second)
            self.assertEqual(retry["embedded_chunks"], 1)
            latest = [doc["version"] for doc in store.list_documents() if doc["is_latest"]]
            self.assertEqual(latest, ["v2"])

    def test_separated_agents_and_langgraph_retry_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            emb = CountingHashEmbeddings()
            store = ToSStore(storage_dir=tmp, embeddings=emb)
            store.add_documents(build_demo_documents())

            # Test PlannerAgent DAG topological sort
            planner_mock = ScriptedQwenMock(
                replies=[
                    '{"version_mode": "all", "sub_queries": ['
                    '{"id": "q3", "text": "Compare Y1 and Y2", "type": "synthesis", "depends_on": ["q1", "q2"]}, '
                    '{"id": "q1", "text": "YouTube Election Integrity Y1", "type": "lookup", "depends_on": []}, '
                    '{"id": "q2", "text": "YouTube Election Integrity Y2", "type": "lookup", "depends_on": []}]}'
                ]
            )
            steps, mode = PlannerAgent(llm=planner_mock).plan_with_mode("Что изменилось между Y1 и Y2?")
            self.assertEqual(mode, "all")
            self.assertEqual(steps[-1]["id"], "q3")

            # Test baseline_rag with min_score=-1 compatibility
            retriever = RetrieverAgent(store=store, embeddings=emb)
            base_out = baseline_rag(
                retriever,
                "Rule 5 pseudonym",
                k=2,
                llm=ScriptedQwenMock(replies=["Pseudonyms are allowed [1]."]),
                company="Reddit",
            )
            self.assertIn("[1]", base_out["answer"])

            # Test CriticAgent exhausted search_more -> insufficient guard
            critic = CriticAgent(
                llm=ScriptedQwenMock(
                    replies=['{"decision": "search_more", "reason": "Missing hours", "follow_up_query": "hours"}']
                )
            )
            verdict = critic.evaluate(
                "How many hours?",
                evidence=[{"chunk_id": "c1", "company": "Reddit", "document": "Guidelines", "version": "R2", "clause": "Rule 2", "heading_path": "Rule 2", "page": -1, "text": "Spam is prohibited."}],
                search_exhausted=True,
            )
            self.assertEqual(verdict.decision, "insufficient")

            # Test full LangGraph 2-attempt retry loop
            graph_llm = ScriptedQwenMock(
                replies=[
                    '<think>Compare Y1 and Y2</think>{"version_mode": "latest", "sub_queries": ["YouTube Election Integrity"]}',
                    '{"decision": "search_more", "reason": "Need Y1 version", "version_relation": "unknown", "follow_up_query": "U.S. Presidential election 2020 rigged"}',
                    '{"decision": "pass", "confirmed_evidence_ids": ["$retrieved"], "reason": "Both Y1 and Y2 excerpts retrieved", "version_relation": "changed_scope", "follow_up_query": ""}',
                    "<think></think>В Y1 упоминались выборы США, а в Y2 этот пункт удалён [1][2].",
                ]
            )
            graph = build_rag_graph(store=store, llm=graph_llm, top_k=2)
            out = graph.invoke({"question": "Что изменилось в Election Integrity между Y1 и Y2?", "company": "YouTube"})
            self.assertEqual(out["attempts"], 2)
            self.assertEqual(out["critic_decision"], "pass")
            self.assertEqual(out["version_relation"], "changed_scope")
            self.assertIn("[1]", out["answer"])
            self.assertNotIn("<think>", out["answer"])

    def test_fastapi_upload_json_export_and_ask_endpoints(self) -> None:
        from fastapi.testclient import TestClient
        import app as web_app

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_store = ToSStore(storage_dir=tmp_path / "store", embeddings=CountingHashEmbeddings())
            test_doc_agent = DocumentAgent(output_dir=tmp_path / "processed")
            mock_llm = ScriptedQwenMock(
                replies=[
                    # Simple single-fact question uses Planner fast-path (skips Planner LLM call!)
                    '{"decision": "pass", "confirmed_evidence_ids": ["$retrieved"], "reason": "Refund clause found", "version_relation": "none", "follow_up_query": ""}',
                    "Refunds are available within 14 days of purchase [1].",
                ]
            )
            orig_store, orig_graph, orig_uploads, orig_doc_agent = (
                web_app.store,
                web_app._rag_graph,
                web_app.UPLOADS_DIR,
                web_app.doc_agent,
            )
            try:
                web_app.store = test_store
                web_app.doc_agent = test_doc_agent
                web_app._rag_graph = build_rag_graph(store=test_store, llm=mock_llm, top_k=3)
                web_app.UPLOADS_DIR = tmp_path / "uploads"
                web_app.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

                client = TestClient(web_app.app)
                self.assertEqual(client.get("/").status_code, 200)

                tos_md = b"# Acme Terms of Service\n\n## 4.2 Refunds\nCustomers may request a full refund within 14 days of purchase."
                up = client.post(
                    "/api/upload",
                    data={"company": "Acme Corp", "doc_name": "Terms of Service", "version": "2026-01", "is_latest": "true"},
                    files={"file": ("acme_tos.md", io.BytesIO(tos_md), "text/markdown")},
                )
                self.assertEqual(up.status_code, 200)
                up_json = up.json()
                self.assertEqual(up_json["company"], "Acme Corp")
                self.assertTrue(Path(up_json["json_path"]).is_file())
                self.assertGreaterEqual(up_json["stats"]["total_chunks"], 1)

                # Verify JSON export endpoint returns canonical DocumentPackageJSON
                doc_id = up_json["doc_ids"][0]
                json_res = client.get("/api/document-json", params={"doc_id": doc_id})
                self.assertEqual(json_res.status_code, 200)
                pkg_data = json_res.json()
                self.assertEqual(pkg_data["schema_version"], "1.0")
                self.assertEqual(pkg_data["document"]["company"], "Acme Corp")
                self.assertGreaterEqual(len(pkg_data["chunks"]), 1)

                # Verify /api/ask uses the indexed JSON document
                ask_res = client.post(
                    "/api/ask",
                    json={"question": "What is Acme's refund window?", "company": "Acme Corp", "doc_id": doc_id},
                )
                self.assertEqual(ask_res.status_code, 200)
                body = ask_res.json()
                self.assertEqual(body["critic_decision"], "pass")
                self.assertIn("14 days", body["answer"])
                self.assertEqual(body["sources"][0]["clause"], "4.2")
            finally:
                web_app.store = orig_store
                web_app._rag_graph = orig_graph
                web_app.UPLOADS_DIR = orig_uploads
                web_app.doc_agent = orig_doc_agent

    def test_web_answer_sanitization_and_russian_ui(self) -> None:
        from fastapi.testclient import TestClient
        import app as web_app

        # 1. Paired <think> and <thought> tags
        self.assertEqual(
            web_app.sanitize_answer_output("<think>internal</think>Ответ [1]."),
            "Ответ [1].",
        )
        self.assertEqual(
            web_app.sanitize_answer_output("<thought>check</thought>Ответ [1]."),
            "Ответ [1].",
        )

        # 2. Orphan closing </think> tag (e.g. vLLM/SGLang prompt ended with <think>)
        self.assertEqual(
            web_app.sanitize_answer_output("Thinking Process:\n1. Analyze...\n</think>\nОтвет [1]."),
            "Ответ [1].",
        )

        # 3. Unclosed <think> returns Russian fallback without leaking reasoning
        fallback = web_app.sanitize_answer_output("<think>truncated reasoning...")
        self.assertTrue(fallback)
        self.assertNotIn("<think>", fallback)
        self.assertNotIn("truncated reasoning", fallback)

        # 4. Untagged "Thinking Process:" preamble without tags
        untagged = (
            "Thinking Process:\n\n"
            "1. **Analyze the Request:** user asks about refunds.\n\n"
            "2. **Draft:** write a grounded answer.\n\n"
            "Согласно пункту 4.2, возврат возможен в течение 14 дней [1]."
        )
        self.assertEqual(
            web_app.sanitize_answer_output(untagged),
            "Согласно пункту 4.2, возврат возможен в течение 14 дней [1].",
        )

        # 5. Untagged preamble with explicit Final Answer marker
        with_marker = (
            "Thinking Process:\n"
            "Let's check the excerpts carefully.\n"
            "Final Answer:\n"
            "Возврат доступен в течение 14 дней [1]."
        )
        self.assertEqual(
            web_app.sanitize_answer_output(with_marker),
            "Возврат доступен в течение 14 дней [1].",
        )

        # 6. Normal clean Russian & English answers with numbered lists remain untouched
        clean_ru = "Согласно пункту 4.2 [1]:\n1. Срок возврата — 14 дней.\n2. Запрос подаётся по email."
        self.assertEqual(web_app.sanitize_answer_output(clean_ru), clean_ru)
        clean_en = "Refunds are available within 14 days of purchase [1]."
        self.assertEqual(web_app.sanitize_answer_output(clean_en), clean_en)

        # 7. Russian web UI without internal agent trace + /api/ask orphan </think> stripping
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_store = ToSStore(storage_dir=tmp_path / "store", embeddings=CountingHashEmbeddings())
            test_doc_agent = DocumentAgent(output_dir=tmp_path / "processed")
            mock_llm = ScriptedQwenMock(
                replies=[
                    '{"decision": "pass", "confirmed_evidence_ids": ["$retrieved"], "reason": "Refund clause found", "version_relation": "none", "follow_up_query": ""}',
                    "Thinking Process:\n1. Check excerpt [1].\n</think>\nВозврат возможен в течение 14 дней [1].",
                ]
            )
            orig_store, orig_graph, orig_uploads, orig_doc_agent = (
                web_app.store,
                web_app._rag_graph,
                web_app.UPLOADS_DIR,
                web_app.doc_agent,
            )
            try:
                web_app.store = test_store
                web_app.doc_agent = test_doc_agent
                web_app._rag_graph = build_rag_graph(store=test_store, llm=mock_llm, top_k=3)
                web_app.UPLOADS_DIR = tmp_path / "uploads"
                web_app.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

                client = TestClient(web_app.app)
                page = client.get("/")
                self.assertEqual(page.status_code, 200)
                html = page.text
                self.assertIn('lang="ru"', html)
                self.assertIn("Комплаенс-Ассистент", html)
                self.assertIn("База документов", html)
                self.assertIn("Загрузка документа", html)
                self.assertNotIn("Agent Trace", html)
                self.assertNotIn("Planner:", html)
                self.assertNotIn("Critic:", html)
                self.assertNotIn("Plan -> Retrieve -> Critic -> Answer", html)

                tos_md = b"# Acme Terms\n\n## 4.2 Refunds\nFull refund within 14 days of purchase."
                up = client.post(
                    "/api/upload",
                    data={"company": "Acme Corp", "doc_name": "Terms", "version": "2026-01", "is_latest": "true"},
                    files={"file": ("acme.md", io.BytesIO(tos_md), "text/markdown")},
                )
                self.assertEqual(up.status_code, 200)
                doc_id = up.json()["doc_ids"][0]

                ask_res = client.post(
                    "/api/ask",
                    json={"question": "Какой срок возврата?", "company": "Acme Corp", "doc_id": doc_id},
                )
                self.assertEqual(ask_res.status_code, 200)
                answer = ask_res.json()["answer"]
                self.assertEqual(answer, "Возврат возможен в течение 14 дней [1].")
                self.assertNotIn("</think>", answer)
                self.assertNotIn("Thinking Process", answer)

                # Verify async polling flow (/api/ask-async + /api/ask-status/{job_id})
                import time

                mock_llm.cursor = 0
                start_res = client.post(
                    "/api/ask-async",
                    json={"question": "Какой срок возврата?", "company": "Acme Corp", "doc_id": doc_id},
                )
                self.assertEqual(start_res.status_code, 200)
                job_id = start_res.json()["job_id"]
                self.assertTrue(job_id)

                poll_body = None
                for _ in range(50):
                    poll_res = client.get(f"/api/ask-status/{job_id}")
                    self.assertEqual(poll_res.status_code, 200)
                    poll_body = poll_res.json()
                    if poll_body["status"] != "running":
                        break
                    time.sleep(0.02)
                self.assertIsNotNone(poll_body)
                self.assertEqual(poll_body["status"], "done")
                self.assertEqual(poll_body["result"]["answer"], "Возврат возможен в течение 14 дней [1].")
                self.assertEqual(poll_body["result"]["sources"][0]["clause"], "4.2")
                self.assertEqual(client.get(f"/api/ask-status/{job_id}").json(), poll_body)

                # Missing job returns Russian 404
                missing = client.get("/api/ask-status/nonexistent-job")
                self.assertEqual(missing.status_code, 404)
                self.assertIn("не найден", missing.json()["detail"])

                # Cloudflare 524 HTML error is converted to clean Russian text
                cf_msg = web_app._format_exception_detail(
                    RuntimeError("<!DOCTYPE html><html><title>trycloudflare.com | 524: A timeout occurred</title></html>")
                )
                self.assertNotIn("<html", cf_msg.lower())
                self.assertIn("тайм-аут", cf_msg.lower())
            finally:
                web_app.store = orig_store
                web_app._rag_graph = orig_graph
                web_app.UPLOADS_DIR = orig_uploads
                web_app.doc_agent = orig_doc_agent


if __name__ == "__main__":
    unittest.main()
