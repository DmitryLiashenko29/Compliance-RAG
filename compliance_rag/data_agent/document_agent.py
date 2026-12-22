"""Dedicated Document Agent: converts official ToS files into canonical JSON hand-off files.

Works with the shared local / Google Colab LLM (`get_llm`) and embedding model
(`get_embeddings`) on the same level as PlannerAgent, RetrieverAgent, AnswerAgent,
and CriticAgent:
  - Semantic document analysis & summarization via `self.llm`
  - Batch semantic chunk summarization, keyword/question extraction & contextualization via `self.llm`
  - Chunk vector embeddings generation & sidecar persistence via `self.embeddings`
  - Graceful deterministic fallback if the LLM or embedding backend is unreachable
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from compliance_rag.data_agent.chunker import LegalChunker
from compliance_rag.data_agent.file_converter import LOADERS, load_document, load_markdown_string
from compliance_rag.data_agent.metadata import (
    MetadataAgent,
    _CONTENT_TYPES,
    _DOC_TYPES,
    _infer_doc_type,
    _infer_language,
    build_document_metadata,
    build_fast_metadata,
)
from compliance_rag.data_agent.schemas import (
    Chunk,
    ChunkingConfig,
    DocumentMetadata,
    DocumentMetadataLLM,
    DocumentPackageJSON,
    LoadedFile,
    slug,
)
from compliance_rag.llm import extract_json, get_embeddings, get_agent_llm, provider_error_detail, strip_thinking

log = logging.getLogger(__name__)

CHUNKS_PER_CALL = 6
MAX_DOC_CHARS = 30_000

DOC_ANALYSIS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are the Document Agent in a Terms-of-Service Compliance RAG system.\n"
            "Analyze the official policy/ToS document and extract concise semantic metadata.\n"
            "Return ONLY a JSON object with keys: title, doc_type, language, summary.\n"
            "Rules:\n"
            "- doc_type must be one of: terms_of_service, privacy_policy, community_guidelines, "
            "policy, contract, manual, report, faq, spec, other.\n"
            "- language must be an ISO 639-1 code (e.g. 'en', 'ru').\n"
            "- summary must be 2-4 concise sentences describing the document's scope and key rules.\n"
            "- Output strictly valid JSON only, without explanations.",
        ),
        (
            "human",
            "<document company='{company}' name='{doc_name}' source='{source}'>\n"
            "{text}\n"
            "</document>\n\nReturn JSON only.",
        ),
    ]
)

CHUNK_SUMMARIZE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are the Document Agent in a Terms-of-Service Compliance RAG system.\n"
            "Semantically summarize and annotate each document chunk to improve retrieval.\n"
            "Return ONLY a JSON object:\n"
            '{{"chunks": [{{"chunk_index": 0, "summary": "...", "keywords": ["..."], '
            '"questions": ["..."], "content_type": "rule", "context": "..."}}]}}\n'
            "Rules:\n"
            "- summary: 1 concise sentence capturing the core rule or statement of the chunk.\n"
            "- keywords: 3-8 specific legal/policy terms from the chunk.\n"
            "- questions: 2-4 realistic user questions this chunk answers.\n"
            "- content_type: one of definition, rule, obligation, right, limitation, procedure, pricing, contact, other.\n"
            "- context: 1 sentence situating this chunk within the whole document.\n"
            "- Output strictly valid JSON only, without explanations.",
        ),
        (
            "human",
            "Document title: {title}\nDocument summary: {summary}\n\n{chunks}\n\n"
            "Return valid JSON only for each chunk_index above.",
        ),
    ]
)


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class DocumentAgent:
    """Ingests ToS documents, runs LegalChunker, enriches via Colab/local LLM, embeds chunks,
    and writes canonical JSON hand-off files for downstream agents."""

    def __init__(
        self,
        output_dir: str | Path = "data/processed",
        chunking_config: ChunkingConfig | None = None,
        metadata_agent: MetadataAgent | None = None,
        llm: BaseChatModel | None = None,
        embeddings: Embeddings | None = None,
        use_llm: bool | None = None,
        compute_embeddings: bool | None = None,
        batch_size: int = CHUNKS_PER_CALL,
        max_doc_chars: int = MAX_DOC_CHARS,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = chunking_config or ChunkingConfig()
        self.metadata_agent = metadata_agent
        self._llm = llm
        self._embeddings = embeddings
        self._use_llm = use_llm
        self._compute_embeddings = compute_embeddings
        self.batch_size = max(1, batch_size)
        self.max_doc_chars = max_doc_chars
        self.chunker = LegalChunker(self.config)
        self.manifest_path = self.output_dir / "manifest.json"

    @property
    def use_llm(self) -> bool:
        """Whether LLM summarization/enrichment is active.

        Auto-enables whenever an LLM instance is injected or a Colab/local backend
        env var (LOCAL_LLM_BACKEND, OLLAMA_BASE_URL, LLM_BASE_URL) is configured.
        """
        if self._use_llm is not None:
            return self._use_llm
        if self._llm is not None:
            return True
        return any(os.getenv(k) for k in ("LOCAL_LLM_BACKEND", "OLLAMA_BASE_URL", "LLM_BASE_URL"))

    @property
    def compute_embeddings(self) -> bool:
        """Whether chunk vector embedding generation is active.

        Auto-enables whenever an Embeddings instance is injected or a Colab/local
        backend env var is configured.
        """
        if self._compute_embeddings is not None:
            return self._compute_embeddings
        if self._embeddings is not None:
            return True
        return any(
            os.getenv(k)
            for k in ("LOCAL_LLM_BACKEND", "LOCAL_EMBED_BACKEND", "OLLAMA_BASE_URL", "EMBED_BASE_URL", "LLM_BASE_URL")
        )

    @property
    def llm(self) -> BaseChatModel:
        """Lazily resolve the shared Colab / local Qwen chat model."""
        if self._llm is None:
            self._llm = get_agent_llm("document")
        return self._llm

    @property
    def embeddings(self) -> Embeddings:
        """Lazily resolve the shared Colab / local embedding model."""
        if self._embeddings is None:
            self._embeddings = get_embeddings()
        return self._embeddings

    def _target_json_path(self, company: str, doc_name: str, version: str) -> Path:
        return self.output_dir / slug(company) / f"{slug(doc_name)}__{slug(version)}.json"

    @staticmethod
    def _embeddings_sidecar_path(json_path: Path) -> Path:
        return json_path.with_suffix(".embeddings.json")

    @staticmethod
    def _is_llm_enriched(pkg: DocumentPackageJSON) -> bool:
        if pkg.document.summary.strip():
            return True
        return any(bool(c.summary or c.keywords or c.context) for c in pkg.chunks)

    def summarize_document(
        self,
        loaded: LoadedFile,
        company: str,
        doc_name: str,
    ) -> DocumentMetadataLLM:
        """Call the Colab/local LLM to extract document-level semantic metadata and summary."""
        chain = DOC_ANALYSIS_PROMPT | self.llm
        raw_msg = chain.invoke(
            {
                "company": company,
                "doc_name": doc_name,
                "source": loaded.source,
                "text": loaded.full_text[: self.max_doc_chars],
            }
        )
        raw_text = raw_msg.content if isinstance(raw_msg.content, str) else str(raw_msg.content)
        parsed = extract_json(strip_thinking(raw_text)) or {}

        doc_type = str(parsed.get("doc_type", "")).strip().lower()
        if doc_type not in _DOC_TYPES:
            doc_type = _infer_doc_type(doc_name or loaded.source)

        return DocumentMetadataLLM(
            title=str(parsed.get("title") or f"{company} {doc_name}".strip() or loaded.source).strip(),
            doc_type=doc_type,  # type: ignore[arg-type]
            language=str(parsed.get("language") or _infer_language(loaded.full_text)).strip()[:8],
            summary=str(parsed.get("summary") or "").strip(),
        )

    def summarize_chunks(
        self,
        chunks: list[Chunk],
        doc_meta: DocumentMetadataLLM,
    ) -> list[Chunk]:
        """Call the Colab/local LLM in batches to semantically summarize and annotate each chunk."""
        if not chunks:
            return chunks

        by_index = {c.chunk_index: c for c in chunks}
        chain = CHUNK_SUMMARIZE_PROMPT | self.llm
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            chunks_xml = "\n\n".join(
                f"<chunk index='{c.chunk_index}' section='{' > '.join(c.heading_path)}'>\n"
                f"{c.text}\n</chunk>"
                for c in batch
            )
            try:
                raw_msg = chain.invoke(
                    {
                        "title": doc_meta.title,
                        "summary": doc_meta.summary,
                        "chunks": chunks_xml,
                    }
                )
                raw_text = raw_msg.content if isinstance(raw_msg.content, str) else str(raw_msg.content)
                parsed = extract_json(strip_thinking(raw_text)) or {}
                for item in parsed.get("chunks", []):
                    if not isinstance(item, dict):
                        continue
                    c = by_index.get(item.get("chunk_index"))
                    if c is None:
                        continue
                    summary = str(item.get("summary", "")).strip()
                    if summary:
                        c.summary = summary
                    if isinstance(item.get("keywords"), list):
                        c.keywords = [str(k).strip() for k in item["keywords"] if str(k).strip()]
                    if isinstance(item.get("questions"), list):
                        c.questions = [str(q).strip() for q in item["questions"] if str(q).strip()]
                    ct = str(item.get("content_type", "")).strip().lower()
                    if ct in _CONTENT_TYPES:
                        c.content_type = ct
                    context = str(item.get("context", "")).strip()
                    if context:
                        c.context = context
            except Exception as exc:
                if provider_error_detail(exc):
                    raise
                log.warning("DocumentAgent chunk batch %d LLM enrichment failed (%s)", start // self.batch_size, type(exc).__name__)
        return chunks

    def embed_chunks(
        self,
        chunks: list[Chunk],
        doc_meta: DocumentMetadata,
    ) -> dict[str, list[float]]:
        """Compute contextualized vector embeddings for all chunks via the Colab/local embedding model."""
        if not chunks:
            return {}
        texts = [c.embedding_text(doc_meta) for c in chunks]
        vectors = self.embeddings.embed_documents(texts)
        return {
            c.chunk_id: [float(x) for x in vec]
            for c, vec in zip(chunks, vectors)
        }

    def find_semantic_duplicates(
        self,
        vectors: dict[str, list[float]],
        threshold: float = 0.96,
    ) -> list[tuple[str, str, float]]:
        """Identify near-duplicate chunk pairs using cosine similarity over chunk embeddings."""
        items = list(vectors.items())
        duplicates: list[tuple[str, str, float]] = []
        for i in range(len(items)):
            id_a, vec_a = items[i]
            for j in range(i + 1, len(items)):
                id_b, vec_b = items[j]
                sim = _cosine_similarity(vec_a, vec_b)
                if sim >= threshold:
                    duplicates.append((id_a, id_b, round(sim, 4)))
        return duplicates

    def _save_embeddings(
        self,
        json_path: Path,
        doc_id: str,
        vectors: dict[str, list[float]],
    ) -> Path:
        emb_path = self._embeddings_sidecar_path(json_path)
        emb_path.parent.mkdir(parents=True, exist_ok=True)
        first_vec = next(iter(vectors.values()), [])
        payload = {
            "doc_id": doc_id,
            "num_vectors": len(vectors),
            "embedding_dim": len(first_vec),
            "vectors": vectors,
        }
        emb_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return emb_path

    def _update_manifest(
        self,
        pkg: DocumentPackageJSON,
        json_path: Path,
        embeddings_path: Path | None = None,
    ) -> None:
        entries: dict[str, dict[str, Any]] = {}
        if self.manifest_path.exists():
            try:
                loaded = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    for item in loaded:
                        if isinstance(item, dict) and "doc_id" in item:
                            entries[item["doc_id"]] = item
            except Exception:
                pass

        m = pkg.document
        entries[m.doc_id] = {
            "doc_id": m.doc_id,
            "company": m.company,
            "document": m.document_name or m.title,
            "version": m.version,
            "is_latest": m.is_latest,
            "content_hash": m.content_hash,
            "num_chunks": pkg.stats.total_chunks,
            "estimated_tokens": pkg.stats.estimated_tokens,
            "llm_enriched": self._is_llm_enriched(pkg),
            "json_path": str(json_path),
            "embeddings_path": str(embeddings_path) if embeddings_path else "",
            "processed_at": m.processed_at,
        }
        ordered = sorted(
            entries.values(),
            key=lambda x: (x["company"].lower(), x["document"].lower(), x["version"]),
        )
        self.manifest_path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")

    def process_loaded(
        self,
        loaded: LoadedFile,
        company: str,
        doc_name: str,
        version: str = "v1",
        is_latest: bool = True,
        force: bool = False,
    ) -> tuple[DocumentPackageJSON, Path]:
        """Chunk a LoadedFile, enrich via LLM, embed chunks, write/cache canonical JSON, and update manifest.json."""
        company_clean = company.strip() or "General"
        doc_clean = doc_name.strip() or "Document"
        ver_clean = version.strip() or "v1"
        doc_id = f"{slug(company_clean)}/{slug(doc_clean)}@{slug(ver_clean)}"
        json_path = self._target_json_path(company_clean, doc_clean, ver_clean)
        emb_sidecar = self._embeddings_sidecar_path(json_path)

        # Fast content-hash cache hit (respects LLM enrichment state)
        if not force and json_path.exists() and self.metadata_agent is None:
            try:
                cached = DocumentPackageJSON.load_json(json_path)
                cache_llm_ok = (not self.use_llm) or self._is_llm_enriched(cached)
                if (
                    cached.document.content_hash == loaded.content_hash
                    and cached.document.is_latest == bool(is_latest)
                    and cached.document.doc_id == doc_id
                    and cache_llm_ok
                ):
                    existing_emb = emb_sidecar if emb_sidecar.is_file() else None
                    self._update_manifest(cached, json_path, embeddings_path=existing_emb)
                    return cached, json_path
            except Exception:
                pass

        t0 = time.perf_counter()
        chunks, stats = self.chunker.chunk_with_stats(loaded.sections, doc_id)

        if self.metadata_agent is not None:
            llm_meta = self.metadata_agent.document_metadata(loaded)
            self.metadata_agent.enrich_chunks(chunks, llm_meta)
            doc_meta = build_document_metadata(
                loaded,
                llm_meta,
                doc_id,
                len(chunks),
                company=company_clean,
                doc_name=doc_clean,
                version=ver_clean,
                is_latest=is_latest,
            )
        elif self.use_llm:
            try:
                llm_meta = self.summarize_document(loaded, company=company_clean, doc_name=doc_clean)
                self.summarize_chunks(chunks, llm_meta)
                doc_meta = build_document_metadata(
                    loaded,
                    llm_meta,
                    doc_id,
                    len(chunks),
                    company=company_clean,
                    doc_name=doc_clean,
                    version=ver_clean,
                    is_latest=is_latest,
                )
            except Exception as exc:
                if provider_error_detail(exc):
                    raise
                log.warning("DocumentAgent LLM enrichment unavailable (%s).", type(exc).__name__)
                doc_meta = build_fast_metadata(
                    loaded,
                    doc_id,
                    len(chunks),
                    company=company_clean,
                    doc_name=doc_clean,
                    version=ver_clean,
                    is_latest=is_latest,
                )
        else:
            doc_meta = build_fast_metadata(
                loaded,
                doc_id,
                len(chunks),
                company=company_clean,
                doc_name=doc_clean,
                version=ver_clean,
                is_latest=is_latest,
            )

        saved_emb_path: Path | None = None
        if self.compute_embeddings and chunks:
            try:
                vectors = self.embed_chunks(chunks, doc_meta)
                if vectors:
                    saved_emb_path = self._save_embeddings(json_path, doc_id, vectors)
            except Exception as exc:
                if provider_error_detail(exc):
                    raise
                log.warning("DocumentAgent embeddings unavailable (%s).", type(exc).__name__)

        stats.processing_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        pkg = DocumentPackageJSON(document=doc_meta, stats=stats, chunks=chunks)
        pkg.save_json(json_path)
        self._update_manifest(pkg, json_path, embeddings_path=saved_emb_path)
        return pkg, json_path

    def process_file_to_json(
        self,
        path: str | Path,
        company: str | None = None,
        doc_name: str | None = None,
        version: str = "v1",
        is_latest: bool = True,
        force: bool = False,
    ) -> tuple[DocumentPackageJSON, Path]:
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")
        loaded = load_document(file_path)
        if loaded is None:
            raise ValueError(f"Unsupported file format {file_path.suffix!r}. Supported: {sorted(LOADERS)}")
        company_clean = (company or file_path.parent.name or "General").strip()
        doc_clean = (doc_name or file_path.stem).strip()
        return self.process_loaded(
            loaded, company=company_clean, doc_name=doc_clean, version=version, is_latest=is_latest, force=force
        )

    def process_text_to_json(
        self,
        text: str,
        company: str,
        doc_name: str,
        version: str = "v1",
        is_latest: bool = True,
        source: str = "uploaded_text",
        force: bool = False,
    ) -> tuple[DocumentPackageJSON, Path]:
        loaded = load_markdown_string(text, source=source)
        return self.process_loaded(
            loaded, company=company, doc_name=doc_name, version=version, is_latest=is_latest, force=force
        )

    def process_directory_to_json(
        self,
        folder: str | Path,
        default_company: str | None = None,
        force: bool = False,
    ) -> list[tuple[DocumentPackageJSON, Path]]:
        root = Path(folder)
        results: list[tuple[DocumentPackageJSON, Path]] = []
        for f in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in LOADERS):
            rel = f.relative_to(root)
            company = default_company or (rel.parts[0] if len(rel.parts) > 1 else root.name)
            results.append(
                self.process_file_to_json(f, company=company, doc_name=f.stem, version="v1", is_latest=True, force=force)
            )
        return results
