"""Regression cases for answer handling without a running server or remote model."""
from __future__ import annotations

import json
import re
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_core.messages import BaseMessage
from pydantic import Field
from pymupdf import open as open_pdf

from compliance_rag.data_agent.document_agent import DocumentAgent
from compliance_rag.data_agent.embedding import ToSStore
from compliance_rag.graph import build_rag_graph


class EqualEmbeddings(Embeddings):
    """Deliberately retrieve candidates even when they are unrelated."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class FixtureModel(SimpleChatModel):
    verdict: str = "pass"
    model_answer: str | list[dict[str, Any]] = "Возврат доступен в течение 14 дней {cite}."
    answer_prompts: list[str] = Field(default_factory=list)
    critic_prompts: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "answer_quality_fixture"

    def _call(self, messages: list[BaseMessage], stop=None, **kwargs) -> str | list[dict[str, Any]]:
        prompt = str(messages[-1].content)
        role = str(messages[0].content)
        if "Planner Agent" in role:
            return json.dumps({"version_mode": "latest", "sub_queries": ["срок возврата", "комиссия"]})
        if "Critic Agent" in role:
            self.critic_prompts.append(prompt)
            if self.verdict == "bad":
                return "<think>Truncated"
            hits = re.findall(r"^\[(\d+)\] id=(\S+).*?\n(.*?)(?=\n\n\[\d+\] id=|\Z)", prompt, re.M | re.S)
            confirmed = [chunk_id for _, chunk_id, text in hits if "в течение 14 дней" in text]
            if self.verdict == "wrong-id":
                return json.dumps({"decision": "pass", "confirmed_evidence_ids": ["unknown"]})
            return json.dumps({"decision": self.verdict, "confirmed_evidence_ids": confirmed})
        self.answer_prompts.append(prompt)
        if isinstance(self.model_answer, list):
            return self.model_answer
        match = re.search(r"^\[(\d+)\].*\n.*в течение 14 дней", prompt, re.M)
        return self.model_answer.replace("{cite}", f"[{match[1]}]" if match else "[1]")


class TestAnswerQuality(unittest.TestCase):
    def setUp(self) -> None:
        import app

        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.store = ToSStore(storage_dir=tmp / "store", embeddings=EqualEmbeddings())
        uploads = tmp / "uploads"
        uploads.mkdir()
        self.model = FixtureModel()
        self.enterContext(patch.multiple(
            app,
            store=self.store,
            doc_agent=DocumentAgent(tmp / "processed", use_llm=False, compute_embeddings=False),
            UPLOADS_DIR=uploads,
            _rag_graph=build_rag_graph(self.store, llm=self.model),
        ))
        self.client = self.enterContext(TestClient(app.app))

    def upload(self, name, content, company="Сбер"):
        return self.client.post("/api/upload", data={"company": company}, files={"file": (name, content)})

    def ask(self, question="где там сливы", **scope):
        response = self.client.post("/api/ask", json={"question": question, **scope})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_irrelevant_documents_are_not_presented_as_sources(self) -> None:
        self.assertEqual(self.upload("tasks.txt", "Задание 2. Найдите пересечение множеств.").status_code, 200)
        self.assertEqual(self.upload("rules.html", "<h2>Правила</h2><p>Запрещён спам.</p>", "Другая").status_code, 200)
        self.model.verdict = "insufficient"
        result = self.ask()
        self.assertIn("не нашёл", result["answer"])
        self.assertEqual(result["sources"], [])
        self.assertEqual(self.model.answer_prompts, [])

    def test_async_chat_with_irrelevant_upload(self) -> None:
        self.assertEqual(self.upload("tasks.txt", "Задание 2. Найдите пересечение множеств.").status_code, 200)
        self.model.verdict = "insufficient"
        start = self.client.post("/api/ask-async", json={"question": "где там сливы"})
        self.assertEqual(start.status_code, 200)
        job_id = start.json()["job_id"]
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            response = self.client.get(f"/api/ask-status/{job_id}").json()
            if response["status"] != "running":
                break
            time.sleep(0.01)
        self.assertEqual(response["status"], "done")
        self.assertIn("не нашёл", response["result"]["answer"])
        self.assertEqual(response["result"]["sources"], [])

    def test_citations_contain_only_verified_documents(self) -> None:
        self.assertEqual(self.upload("tasks.txt", "Задание 2. Найдите пересечение множеств.").status_code, 200)
        self.assertEqual(self.upload("policy.md", "## 4.2 Возврат\nВозврат доступен в течение 14 дней.", "Тест").status_code, 200)
        result = self.ask("Какой срок возврата?")
        self.assertEqual(result["answer"], "Возврат доступен в течение 14 дней [1].")
        self.assertEqual([item["document"] for item in result["sources"]], ["policy"])
        self.assertNotIn("пересечение", self.model.answer_prompts[-1])

    def test_rejected_or_nonfinal_output_always_gets_readable_text(self) -> None:
        self.assertEqual(self.upload("policy.md", "## 4.2 Возврат\nВозврат доступен в течение 14 дней.").status_code, 200)
        cases = [
            ("bad", "Это подтверждено [1]."),
            ("wrong-id", "Это подтверждено [1]."),
            ("pass", ""),
            ("pass", "<think>Продолжаю анализ"),
            ("pass", [{"type": "reasoning", "reasoning": "Черновик [1]"}]),
            ("pass", "**[1]**"),
            ("pass", "Это подтверждено [99]."),
            ("pass", "Можно вернуть без ограничений."),
        ]
        for verdict, model_answer in cases:
            with self.subTest(verdict=verdict, output=model_answer):
                self.model.verdict = verdict
                self.model.model_answer = model_answer
                result = self.ask("Какой срок возврата?")
                self.assertEqual(result["sources"], [])
                self.assertGreater(len(result["answer"].strip()), 20)
                self.assertNotIn("Это подтверждено", result["answer"])
                self.assertNotIn("без ограничений", result["answer"])

    def test_invalid_critic_json_explains_the_model_failure(self) -> None:
        self.assertEqual(self.upload("policy.md", "## Возврат\nВозврат доступен в течение 14 дней.").status_code, 200)
        self.model.verdict = "bad"
        result = self.ask("Какой срок возврата?")
        self.assertEqual(result["critic_decision"], "insufficient")
        self.assertEqual(result["answer"], "Не удалось проверить формат решения Критика.")
        self.assertEqual(result["sources"], [])
        self.assertEqual(self.model.answer_prompts, [])

    def test_clarify_and_empty_scope(self) -> None:
        self.assertEqual(self.upload("rules.txt", "Пользователям запрещён спам.").status_code, 200)
        self.model.verdict = "clarify"
        result = self.ask()
        self.assertIn("Уточните", result["answer"])
        self.assertEqual(result["sources"], [])
        result = self.ask(company="Нет такой компании")
        self.assertIn("по выбранному фильтру", result["answer"].lower())
        self.assertEqual(result["sources"], [])

    def test_partial_answer_and_selected_company(self) -> None:
        self.assertEqual(self.upload("policy.md", "## 4.2 Возврат\nВозврат доступен в течение 14 дней.").status_code, 200)
        self.assertEqual(self.upload("other.txt", "Правило другой компании.", "Другая").status_code, 200)
        self.model.verdict = "insufficient"
        self.model.model_answer = "Возврат доступен в течение 14 дней {cite}. Размер комиссии в материалах не указан."
        result = self.ask("Какой срок возврата и какой размер комиссии?", company="Сбер")
        self.assertIn("комиссии", result["answer"])
        self.assertEqual([item["company"] for item in result["sources"]], ["Сбер"])
        self.assertNotIn("другой компании", self.model.critic_prompts[-1])

    def test_math_pdf_and_selected_document(self) -> None:
        with open_pdf() as document:
            page = document.new_page()
            page.insert_text((50, 50), "Exercise 2. Compute the intersection of sets A and B.")
            pdf = document.tobytes()
        uploaded = self.upload("math.pdf", pdf)
        self.assertEqual(uploaded.status_code, 200, uploaded.text)
        self.assertEqual(self.upload("policy.md", "## 4.2 Возврат\nВозврат доступен в течение 14 дней.").status_code, 200)
        # Even with a valid answer in a different document of the same company,
        # document-level scope must take priority.
        result = self.ask("Какой срок возврата?", doc_id=uploaded.json()["doc_ids"][0])
        self.assertIn("не нашёл", result["answer"])
        self.assertEqual(result["sources"], [])
        self.assertNotIn("14 дней", self.model.critic_prompts[-1])

    def test_citation_numbers_are_remapped_to_display_order(self) -> None:
        from app import _answer_for_chat

        sources = [{"chunk_id": chunk_id} for chunk_id in ("unused", "first", "second")]
        answer, used = _answer_for_chat({
            "answer": "Срок [3]. Исключение [2]. Повтор [3].",
            "evidence": sources,
            "confirmed_evidence_ids": ["first", "second"],
        })
        self.assertEqual(answer, "Срок [1]. Исключение [2]. Повтор [1].")
        self.assertEqual(used, [sources[2], sources[1]])

    def test_bad_uploads_and_blank_question(self) -> None:
        for name, content in [("empty.txt", b" "), ("broken.pdf", b"broken"), ("file.csv", b"a,b")]:
            with self.subTest(name=name):
                response = self.upload(name, content)
                self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(self.client.get("/api/documents").json()["documents"], [])
        self.assertEqual(self.client.post("/api/ask", json={"question": " \t"}).status_code, 422)
        self.assertEqual(self.client.post("/api/ask-async", json={"question": " \n"}).status_code, 422)
