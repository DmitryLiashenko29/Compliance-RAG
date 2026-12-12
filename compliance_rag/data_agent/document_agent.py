"""Dedicated Document Agent: converts official ToS files into canonical JSON hand-off files."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from compliance_rag.data_agent.chunker import LegalChunker
from compliance_rag.data_agent.file_converter import LOADERS, load_document, load_markdown_string
from compliance_rag.data_agent.metadata import MetadataAgent, build_document_metadata, build_fast_metadata
from compliance_rag.data_agent.schemas import (
    ChunkingConfig,
    DocumentPackageJSON,
    LoadedFile,
    slug,
)

log = logging.getLogger(__name__)


class DocumentAgent:
    """Ingests ToS documents, runs LegalChunker, and writes canonical JSON files for other agents."""

    def __init__(
        self,
        output_dir: str | Path = "data/processed",
        chunking_config: ChunkingConfig | None = None,
        metadata_agent: MetadataAgent | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = chunking_config or ChunkingConfig()
        self.metadata_agent = metadata_agent
        self.chunker = LegalChunker(self.config)
        self.manifest_path = self.output_dir / "manifest.json"

    def _target_json_path(self, company: str, doc_name: str, version: str) -> Path:
        return self.output_dir / slug(company) / f"{slug(doc_name)}__{slug(version)}.json"

    def _update_manifest(self, pkg: DocumentPackageJSON, json_path: Path) -> None:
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
            "json_path": str(json_path),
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
        """Chunk a LoadedFile, write/cache canonical JSON, and update manifest.json."""
        company_clean = company.strip() or "General"
        doc_clean = doc_name.strip() or "Document"
        ver_clean = version.strip() or "v1"
        doc_id = f"{slug(company_clean)}/{slug(doc_clean)}@{slug(ver_clean)}"
        json_path = self._target_json_path(company_clean, doc_clean, ver_clean)

        # Fast content-hash cache hit
        if not force and json_path.exists() and self.metadata_agent is None:
            try:
                cached = DocumentPackageJSON.load_json(json_path)
                if (
                    cached.document.content_hash == loaded.content_hash
                    and cached.document.is_latest == bool(is_latest)
                    and cached.document.doc_id == doc_id
                ):
                    self._update_manifest(cached, json_path)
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

        stats.processing_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        pkg = DocumentPackageJSON(document=doc_meta, stats=stats, chunks=chunks)
        pkg.save_json(json_path)
        self._update_manifest(pkg, json_path)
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
