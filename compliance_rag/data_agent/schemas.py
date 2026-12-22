"""Pydantic schemas & canonical JSON hand-off contract for the Document Agent."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from langchain_core.documents import Document
from pydantic import BaseModel, Field

DocType = Literal[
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
]
ContentType = Literal[
    "definition",
    "rule",
    "obligation",
    "right",
    "limitation",
    "procedure",
    "pricing",
    "contact",
    "other",
]


def slug(text: str) -> str:
    s = re.sub(r"[^\w]+", "-", text.lower()).strip("-")
    return s or "doc"


class ChunkingConfig(BaseModel):
    """Tunable parameters for structure-aware legal chunking."""

    max_tokens: int = 450
    min_tokens: int = 60
    overlap_tokens: int = 50
    deduplicate: bool = True
    repeat_table_headers: bool = True


# ---------- output of file_converter ----------


class LoadedFile(BaseModel):
    source: str
    file_type: str
    content_hash: str
    sections: list[Document]

    @property
    def full_text(self) -> str:
        return "\n\n".join(s.page_content for s in self.sections)


# ---------- optional local LLM structured metadata ----------


class DocumentMetadataLLM(BaseModel):
    title: str = Field(description="Document title, as written in the document if present")
    doc_type: DocType = Field(default="policy", description="Kind of document")
    language: str = Field(default="en", description="Main language ISO 639-1 code (en, ru, ...)")
    summary: str = Field(default="", description="2-4 sentence summary of what the document covers")


class ChunkMetadataLLM(BaseModel):
    chunk_index: int = Field(description="Copy the index attribute of the chunk exactly")
    summary: str = Field(default="", description="One sentence: what this chunk says")
    keywords: list[str] = Field(default_factory=list, description="3-8 specific keywords/terms from the chunk")
    questions: list[str] = Field(default_factory=list, description="2-4 user questions this chunk answers")
    content_type: ContentType = Field(default="other", description="Main type of content in the chunk")
    context: str = Field(default="", description="One sentence situating the chunk within the whole document")


class ChunkBatchLLM(BaseModel):
    chunks: list[ChunkMetadataLLM] = Field(default_factory=list)


# ---------- final objects handed to the other agents ----------


class DocumentMetadata(DocumentMetadataLLM):
    doc_id: str
    source: str
    file_type: str
    content_hash: str
    num_chunks: int
    company: str = "General"
    document_name: str = ""
    version: str = "v1"
    # --- versioning (filled for OpenTermsArchive or multi-version uploads) ---
    document_key: str | None = None
    service: str | None = None
    document_type: str | None = None
    version_date: str | None = None
    valid_until: str | None = None
    commit: str | None = None
    is_latest: bool = True
    previous_doc_id: str | None = None
    removed_sections: list[str] = Field(default_factory=list)
    processed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    chunk_index: int
    prev_chunk_id: str | None = None
    next_chunk_id: str | None = None
    text: str
    heading_path: list[str]
    section_level: int = 0
    page: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    char_count: int
    line_start: int | None = None
    line_end: int | None = None
    token_estimate: int
    content_hash: str = ""
    has_table: bool = False
    has_list: bool = False
    subclauses: list[str] = Field(default_factory=list)
    defined_terms: list[str] = Field(default_factory=list)
    cross_references: list[str] = Field(default_factory=list)
    summary: str | None = None
    keywords: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    content_type: str | None = None
    context: str | None = None
    clause: str | None = None
    clause_title: str | None = None
    change_status: str | None = None

    def embedding_text(self, doc_meta: DocumentMetadata) -> str:
        doc_label = doc_meta.document_name or doc_meta.title
        section = " > ".join(self.heading_path) or "General"
        header = (
            f"Company: {doc_meta.company} | Document: {doc_label} | Version: {doc_meta.version}\n"
            f"Section: {section}"
        )
        ctx = f"\nContext: {self.context}" if self.context else ""
        return f"{header}{ctx}\n\n{self.text}"

    def flat_metadata(self) -> dict:
        clause_val = self.clause or self.clause_title or (self.heading_path[-1] if self.heading_path else "General")
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "chunk_index": self.chunk_index,
            "prev_chunk_id": self.prev_chunk_id or "",
            "next_chunk_id": self.next_chunk_id or "",
            "heading_path": " > ".join(self.heading_path) or "General",
            "section_level": self.section_level,
            "page": self.page if self.page is not None else -1,
            "char_start": self.char_start if self.char_start is not None else -1,
            "char_end": self.char_end if self.char_end is not None else -1,
            "line_start": self.line_start if self.line_start is not None else -1,
            "line_end": self.line_end if self.line_end is not None else -1,
            "content_hash": self.content_hash,
            "has_table": self.has_table,
            "has_list": self.has_list,
            "subclauses": ", ".join(self.subclauses),
            "defined_terms": ", ".join(self.defined_terms),
            "cross_references": ", ".join(self.cross_references),
            "summary": self.summary or "",
            "keywords": ", ".join(self.keywords),
            "questions": " | ".join(self.questions),
            "content_type": self.content_type or "",
            "clause": clause_val,
            "clause_title": self.clause_title or "",
            "change_status": self.change_status or "",
        }

    def to_document(self, doc_meta: DocumentMetadata) -> Document:
        doc_label = doc_meta.document_name or doc_meta.title
        return Document(
            id=self.chunk_id,
            page_content=self.embedding_text(doc_meta),
            metadata={
                **self.flat_metadata(),
                "company": doc_meta.company or doc_meta.service or "General",
                "document": doc_label,
                "version": doc_meta.version or doc_meta.version_date or "v1",
                "raw_text": self.text,
                "title": doc_meta.title,
                "source": doc_meta.source,
                "doc_type": doc_meta.doc_type,
                "language": doc_meta.language,
                "document_key": doc_meta.document_key or doc_meta.doc_id,
                "service": doc_meta.service or doc_meta.company,
                "version_date": doc_meta.version_date or doc_meta.version,
                "commit": doc_meta.commit or "",
                "valid_until": doc_meta.valid_until or "",
                "is_latest": bool(doc_meta.is_latest),
            },
        )


class IngestionStats(BaseModel):
    total_sections: int = 0
    total_chunks: int = 0
    total_chars: int = 0
    estimated_tokens: int = 0
    deduplicated_chunks: int = 0
    processing_ms: float = 0.0


class DocumentPackageJSON(BaseModel):
    """Canonical JSON hand-off contract produced by DocumentAgent for downstream agents."""

    schema_version: str = "1.0"
    document: DocumentMetadata
    stats: IngestionStats = Field(default_factory=IngestionStats)
    chunks: list[Chunk]

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> DocumentPackageJSON:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def to_documents(self, json_path: str | None = None) -> list[Document]:
        docs: list[Document] = []
        jp = str(json_path) if json_path else ""
        for chunk in self.chunks:
            doc = chunk.to_document(self.document)
            doc.metadata["json_path"] = jp
            docs.append(doc)
        return docs
