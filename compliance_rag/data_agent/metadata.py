"""Document & chunk metadata builder (deterministic by default + optional local Qwen LLM)."""
from __future__ import annotations

import logging
import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from compliance_rag.data_agent.schemas import (
    Chunk,
    DocumentMetadata,
    DocumentMetadataLLM,
    LoadedFile,
)
from compliance_rag.llm import extract_json, get_agent_llm, provider_error_detail

log = logging.getLogger(__name__)

CHUNKS_PER_CALL = 6
MAX_DOC_CHARS = 30_000

DOC_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You extract concise metadata from official Terms of Service / policy documents.\n"
            "Return ONLY a JSON object with keys: title, doc_type, language, summary.\n"
            "doc_type must be one of: terms_of_service, privacy_policy, community_guidelines, "
            "policy, contract, manual, report, faq, spec, other.",
        ),
        ("human", "<document source='{source}'>\n{text}\n</document>\n\nReturn JSON only."),
    ]
)

CHUNK_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You annotate document chunks for retrieval. Return ONLY a JSON object:\n"
            '{{"chunks": [{{"chunk_index": 0, "summary": "...", "keywords": ["..."], '
            '"questions": ["..."], "content_type": "rule", "context": "..."}}]}}',
        ),
        (
            "human",
            "Document title: {title}\nDocument summary: {summary}\n\n{chunks}\n\n"
            "Return valid JSON only for each chunk_index above.",
        ),
    ]
)

_DOC_TYPES = {
    "terms_of_service",
    "privacy_policy",
    "community_guidelines",
    "policy",
    "contract",
    "manual",
    "report",
    "faq",
    "spec",
    "other",
}
_CONTENT_TYPES = {
    "definition",
    "rule",
    "obligation",
    "right",
    "limitation",
    "procedure",
    "pricing",
    "contact",
    "other",
}


def _infer_doc_type(name: str) -> str:
    low = name.lower()
    if "privacy" in low or "конфиденциальност" in low:
        return "privacy_policy"
    if "guideline" in low or "правила сообщества" in low:
        return "community_guidelines"
    if "terms" in low or "tos" in low or "соглашен" in low:
        return "terms_of_service"
    return "policy"


def _infer_language(text: str) -> str:
    cyrillic = len(re.findall(r"[а-яА-ЯёЁ]", text[:2000]))
    latin = len(re.findall(r"[a-zA-Z]", text[:2000]))
    return "ru" if cyrillic > latin else "en"


class MetadataAgent:
    """Optional local-Qwen metadata enrichment (uses compliance_rag.llm.get_llm only)."""

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        batch_size: int = CHUNKS_PER_CALL,
        max_doc_chars: int = MAX_DOC_CHARS,
    ) -> None:
        self._llm = llm
        self.batch_size = batch_size
        self.max_doc_chars = max_doc_chars

    @property
    def llm(self) -> BaseChatModel:
        if self._llm is None:
            self._llm = get_agent_llm("document")
        return self._llm

    def document_metadata(self, doc: LoadedFile) -> DocumentMetadataLLM:
        chain = DOC_PROMPT | self.llm
        raw_msg = chain.invoke({"source": doc.source, "text": doc.full_text[: self.max_doc_chars]})
        raw_text = raw_msg.content if isinstance(raw_msg.content, str) else str(raw_msg.content)
        parsed = extract_json(raw_text) or {}

        doc_type = str(parsed.get("doc_type", "")).strip().lower()
        if doc_type not in _DOC_TYPES:
            doc_type = _infer_doc_type(doc.source)

        return DocumentMetadataLLM(
            title=str(parsed.get("title") or doc.source).strip(),
            doc_type=doc_type,  # type: ignore[arg-type]
            language=str(parsed.get("language") or _infer_language(doc.full_text)).strip()[:8],
            summary=str(parsed.get("summary") or "").strip(),
        )

    def enrich_chunks(self, chunks: list[Chunk], doc_meta: DocumentMetadataLLM) -> list[Chunk]:
        by_index = {c.chunk_index: c for c in chunks}
        chain = CHUNK_PROMPT | self.llm
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            chunks_xml = "\n\n".join(
                f"<chunk index='{c.chunk_index}' section='{' > '.join(c.heading_path)}'>\n"
                f"{c.text}\n</chunk>"
                for c in batch
            )
            try:
                raw_msg = chain.invoke(
                    {"title": doc_meta.title, "summary": doc_meta.summary, "chunks": chunks_xml}
                )
                raw_text = raw_msg.content if isinstance(raw_msg.content, str) else str(raw_msg.content)
                parsed = extract_json(raw_text) or {}
                for item in parsed.get("chunks", []):
                    if not isinstance(item, dict):
                        continue
                    c = by_index.get(item.get("chunk_index"))
                    if c is None:
                        continue
                    c.summary = str(item.get("summary", "")).strip() or c.summary
                    if isinstance(item.get("keywords"), list):
                        c.keywords = [str(k).strip() for k in item["keywords"] if str(k).strip()]
                    if isinstance(item.get("questions"), list):
                        c.questions = [str(q).strip() for q in item["questions"] if str(q).strip()]
                    ct = str(item.get("content_type", "")).strip().lower()
                    if ct in _CONTENT_TYPES:
                        c.content_type = ct
                    c.context = str(item.get("context", "")).strip() or c.context
            except Exception as exc:
                if provider_error_detail(exc):
                    raise
                log.warning("Chunk batch %d not enriched: %s", start // self.batch_size, type(exc).__name__)
        return chunks


def build_document_metadata(
    doc: LoadedFile,
    llm_meta: DocumentMetadataLLM,
    doc_id: str,
    num_chunks: int,
    company: str = "General",
    doc_name: str | None = None,
    version: str = "v1",
    is_latest: bool = True,
) -> DocumentMetadata:
    return DocumentMetadata(
        **llm_meta.model_dump(),
        doc_id=doc_id,
        source=doc.source,
        file_type=doc.file_type,
        content_hash=doc.content_hash,
        num_chunks=num_chunks,
        company=company,
        service=company,
        document_name=doc_name or llm_meta.title,
        document_type=doc_name or llm_meta.title,
        version=version,
        version_date=version,
        is_latest=is_latest,
    )


def build_fast_metadata(
    doc: LoadedFile,
    doc_id: str,
    num_chunks: int,
    company: str,
    doc_name: str,
    version: str = "v1",
    is_latest: bool = True,
) -> DocumentMetadata:
    """Deterministic zero-LLM metadata builder (default for fast web uploads)."""
    llm_meta = DocumentMetadataLLM(
        title=f"{company} {doc_name}".strip(),
        doc_type=_infer_doc_type(doc_name),  # type: ignore[arg-type]
        language=_infer_language(doc.full_text),
        summary="",
    )
    return build_document_metadata(
        doc=doc,
        llm_meta=llm_meta,
        doc_id=doc_id,
        num_chunks=num_chunks,
        company=company,
        doc_name=doc_name,
        version=version,
        is_latest=is_latest,
    )
