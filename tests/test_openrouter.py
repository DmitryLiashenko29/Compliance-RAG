"""Exercise the API clients against a local HTTP server without consuming quota."""
import json
import os
import re
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from compliance_rag.data_agent.document_agent import DocumentAgent
from compliance_rag.data_agent.embedding import ToSStore
from compliance_rag.llm import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    LLMConfigurationError,
    ModelResponseError,
    get_agent_llm,
    get_embeddings,
    get_llm,
)


def clear_clients() -> None:
    get_llm.cache_clear()
    get_embeddings.cache_clear()


class OpenRouterTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_clients()
        self.addCleanup(clear_clients)

    def test_native_config_uses_one_key_and_allows_agent_model_override(self) -> None:
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "fixture-only", "CRITIC_LLM_MODEL": "test/critic:free"}, clear=True):
            chat, emb, critic = get_llm(), get_embeddings(), get_agent_llm("critic")
            self.assertEqual(chat.model_name, DEFAULT_CHAT_MODEL)
            self.assertEqual(emb.model, DEFAULT_EMBEDDING_MODEL)
            self.assertEqual(critic.model_name, "test/critic:free")
            self.assertEqual(str(chat.root_client.base_url), "https://openrouter.ai/api/v1/")
            self.assertEqual(chat.openai_api_key.get_secret_value(), emb.openai_api_key.get_secret_value())

    def test_configuration_rejects_missing_key_and_foreign_host(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            for get_client in (get_llm, get_embeddings):
                with self.assertRaisesRegex(LLMConfigurationError, "OPENROUTER_API_KEY"):
                    get_client()
                with patch.dict(os.environ, {"OPENROUTER_API_KEY": "fixture-only", "OPENROUTER_BASE_URL": "https://example.test/v1"}):
                    with self.assertRaisesRegex(LLMConfigurationError, "OPENROUTER_BASE_URL"):
                        get_client()

    def test_http_upload_search_and_citations_with_safe_failure(self) -> None:
        import app

        calls = []
        response_status = 200
        vector = [1.0, 0.0]
        bad_chat = None

        class Provider(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                model = payload["model"]
                answer = None
                if self.path == "/v1/embeddings":
                    calls.append(("embedding", model, self.headers["Authorization"]))
                    answer = {
                        "model": model, "object": "list",
                        "data": [{"index": n, "object": "embedding", "embedding": vector}
                                 for n, _ in enumerate(payload["input"])],
                        "usage": {"prompt_tokens": 2, "total_tokens": 2},
                    }
                elif self.path == "/v1/chat/completions":
                    system, prompt = payload["messages"][0]["content"], payload["messages"][-1]["content"]
                    if "Planner Agent" in system:
                        role = "planner"
                        content = json.dumps({"version_mode": "latest", "sub_queries": ["срок возврата"]})
                    elif "Critic Agent" in system:
                        role = "critic"
                        chunk_id = re.search(r"id=(\S+)", prompt)[1]
                        content = json.dumps({"decision": "pass", "confirmed_evidence_ids": [chunk_id]})
                    else:
                        role = "answer"
                        content = "Возврат доступен в течение 14 дней [1]."
                    calls.append((role, model, self.headers["Authorization"]))
                    answer = {
                        "id": "test", "object": "chat.completion", "created": 1, "model": model,
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": content if bad_chat is None else bad_chat}}],
                    }
                if response_status != 200:
                    answer = {"error": {"message": "provider-internal fixture-only"}}
                self.send_response(response_status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(answer).encode())

        runtime = Path(self.enterContext(tempfile.TemporaryDirectory()))
        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Provider))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        env = {
            "LOCAL_LLM_BACKEND": "openai_compatible",
            "LLM_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
            "LLM_API_KEY": "fixture-only", "LOCAL_LLM_MODEL": DEFAULT_CHAT_MODEL,
            "LOCAL_EMBED_MODEL": DEFAULT_EMBEDDING_MODEL, "LLM_MAX_RETRIES": "0",
        }
        self.enterContext(patch.dict(os.environ, env, clear=True))
        store = ToSStore(runtime / "store")
        self.enterContext(patch.multiple(
            app, store=store, _rag_graph=None, UPLOADS_DIR=runtime / "uploads",
            doc_agent=DocumentAgent(runtime / "processed", use_llm=False, compute_embeddings=False),
        ))
        client = self.enterContext(TestClient(app.app))

        def upload():
            return client.post("/api/upload", data={"company": "Demo"},
                               files={"file": ("rules.md", "## Возврат\nВозврат доступен в течение 14 дней.")})

        self.assertNotIn("fixture-only", client.get("/api/config").text)
        first = upload()
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(upload().json()["reused_vectors"], 1)
        result = client.post("/api/ask", json={"question": "Какой срок возврата и какие условия?"})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["answer"], "Возврат доступен в течение 14 дней [1].")
        self.assertEqual(result.json()["sources"][0]["company"], "Demo")
        self.assertEqual([call[0] for call in calls], ["embedding", "planner", "embedding", "critic", "answer"])
        self.assertTrue(all(call[2] == "Bearer fixture-only" for call in calls))
        self.assertEqual(get_embeddings().input_tokens, 4)

        # Reload works, and an incompatible model or changed dimension never enters search.
        reloaded = ToSStore(store.storage_dir)
        self.assertTrue(reloaded.search("возврат"))
        with patch.dict(os.environ, {"LOCAL_EMBED_MODEL": "different"}):
            clear_clients()
            before = len(calls)
            with self.assertRaisesRegex(LLMConfigurationError, "несовместим"):
                ToSStore(store.storage_dir).search("возврат")
            self.assertEqual(len(calls), before)
        clear_clients()
        vector = [1.0, 0.0, 0.0]
        with self.assertRaisesRegex(ModelResponseError, "Размерность"):
            reloaded.search("возврат")
        vector = [1.0, 0.0]

        bad_chat = ""
        empty = client.post("/api/ask", json={"question": "Срок возврата и условия?"})
        self.assertIn("пустой ответ", empty.json()["detail"])
        bad_chat = None
        for response_status in (401, 402, 403, 404, 429, 503):
            with self.subTest(status=response_status):
                response = client.post("/api/ask", json={"question": "Срок возврата?"})
                self.assertEqual(response.status_code, 500)
                self.assertIn(f"HTTP {response_status}", response.json()["detail"])
                self.assertNotIn("fixture-only", response.text)

    def test_legacy_index_is_never_reembedded_implicitly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ToSStore(tmp)
            store.vectors_path.write_text("{}")
            with patch("compliance_rag.data_agent.embedding.get_embeddings") as create_client:
                with self.assertRaisesRegex(LLMConfigurationError, "несовместим"):
                    store._ensure_vectorstore()
                create_client.assert_not_called()
            self.assertEqual(store.vectors_path.read_text(), "{}")
