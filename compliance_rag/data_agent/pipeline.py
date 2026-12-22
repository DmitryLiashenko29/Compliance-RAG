"""Document ingestion pipeline for single files, raw text, and directories + CLI."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from langchain_core.documents import Document

from compliance_rag.data_agent.chunker import LegalChunker
from compliance_rag.data_agent.document_agent import DocumentAgent
from compliance_rag.data_agent.embedding import keyword_search, to_documents
from compliance_rag.data_agent.file_converter import LOADERS, load_document, load_markdown_string
from compliance_rag.data_agent.metadata import MetadataAgent, build_document_metadata, build_fast_metadata
from compliance_rag.data_agent.schemas import Chunk, ChunkingConfig, DocumentMetadata, DocumentPackageJSON, slug

log = logging.getLogger(__name__)


def process_file(
    path: str | Path,
    company: str | None = None,
    doc_name: str | None = None,
    version: str = "v1",
    is_latest: bool = True,
    metadata_agent: MetadataAgent | None = None,
    chunking_config: ChunkingConfig | None = None,
) -> tuple[DocumentMetadata, list[Chunk]] | None:
    file_path = Path(path)
    if not file_path.is_file():
        log.warning("File not found: %s", file_path)
        return None
    loaded = load_document(file_path)
    if loaded is None:
        log.warning("Unsupported file type: %s", file_path)
        return None

    company_clean = (company or file_path.parent.name or "General").strip()
    doc_clean = (doc_name or file_path.stem).strip()
    ver_clean = version.strip() or "v1"
    doc_id = f"{slug(company_clean)}/{slug(doc_clean)}@{slug(ver_clean)}"

    chunks, _ = LegalChunker(chunking_config).chunk_with_stats(loaded.sections, doc_id)
    if metadata_agent is not None:
        llm_meta = metadata_agent.document_metadata(loaded)
        metadata_agent.enrich_chunks(chunks, llm_meta)
        doc_meta = build_document_metadata(
            loaded, llm_meta, doc_id, len(chunks),
            company=company_clean, doc_name=doc_clean, version=ver_clean, is_latest=is_latest,
        )
    else:
        doc_meta = build_fast_metadata(
            loaded, doc_id, len(chunks),
            company=company_clean, doc_name=doc_clean, version=ver_clean, is_latest=is_latest,
        )
    return doc_meta, chunks


def process_file_to_json(
    path: str | Path,
    out_dir: str | Path = "data/processed",
    company: str | None = None,
    doc_name: str | None = None,
    version: str = "v1",
    is_latest: bool = True,
    metadata_agent: MetadataAgent | None = None,
    chunking_config: ChunkingConfig | None = None,
    force: bool = False,
) -> tuple[DocumentPackageJSON, Path]:
    """Process a file through DocumentAgent and write its canonical JSON hand-off file."""
    agent = DocumentAgent(output_dir=out_dir, chunking_config=chunking_config, metadata_agent=metadata_agent)
    return agent.process_file_to_json(
        path, company=company, doc_name=doc_name, version=version, is_latest=is_latest, force=force
    )


def ingest_file(
    path: str | Path,
    company: str | None = None,
    doc_name: str | None = None,
    version: str = "v1",
    is_latest: bool = True,
    metadata_agent: MetadataAgent | None = None,
    json_out_dir: str | Path | None = None,
) -> list[Document]:
    """Ingest a single .pdf/.md/.txt/.html file into LangChain Documents (optionally saving JSON)."""
    if json_out_dir is not None:
        pkg, json_path = process_file_to_json(
            path, out_dir=json_out_dir, company=company, doc_name=doc_name,
            version=version, is_latest=is_latest, metadata_agent=metadata_agent,
        )
        return pkg.to_documents(json_path=str(json_path))

    res = process_file(
        path, company=company, doc_name=doc_name, version=version,
        is_latest=is_latest, metadata_agent=metadata_agent,
    )
    if res is None:
        raise ValueError(f"Cannot ingest file: {path!r}. Supported formats: {sorted(LOADERS)}")
    doc_meta, chunks = res
    return to_documents(chunks, doc_meta)


def ingest_text(
    text: str,
    company: str,
    doc_name: str,
    version: str = "v1",
    is_latest: bool = True,
    source: str = "uploaded_text",
    metadata_agent: MetadataAgent | None = None,
    json_out_dir: str | Path | None = None,
) -> list[Document]:
    """Ingest raw Markdown or plain text into LangChain Documents (optionally saving JSON)."""
    if json_out_dir is not None:
        agent = DocumentAgent(output_dir=json_out_dir, metadata_agent=metadata_agent)
        pkg, json_path = agent.process_text_to_json(
            text, company=company, doc_name=doc_name, version=version, is_latest=is_latest, source=source
        )
        return pkg.to_documents(json_path=str(json_path))

    loaded = load_markdown_string(text, source=source)
    doc_id = f"{slug(company)}/{slug(doc_name)}@{slug(version)}"
    chunks, _ = LegalChunker().chunk_with_stats(loaded.sections, doc_id)
    if metadata_agent is not None:
        llm_meta = metadata_agent.document_metadata(loaded)
        metadata_agent.enrich_chunks(chunks, llm_meta)
        doc_meta = build_document_metadata(
            loaded, llm_meta, doc_id, len(chunks),
            company=company, doc_name=doc_name, version=version, is_latest=is_latest,
        )
    else:
        doc_meta = build_fast_metadata(
            loaded, doc_id, len(chunks),
            company=company, doc_name=doc_name, version=version, is_latest=is_latest,
        )
    return to_documents(chunks, doc_meta)


def ingest_directory(
    folder: str | Path,
    default_company: str | None = None,
    metadata_agent: MetadataAgent | None = None,
    json_out_dir: str | Path | None = None,
) -> list[Document]:
    """Batch-ingest a folder of ToS files (subfolder names act as company names)."""
    root = Path(folder)
    all_docs: list[Document] = []
    for f in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in LOADERS):
        rel = f.relative_to(root)
        company = default_company or (rel.parts[0] if len(rel.parts) > 1 else root.name)
        all_docs.extend(
            ingest_file(
                f, company=company, doc_name=f.stem, version="v1", is_latest=True,
                metadata_agent=metadata_agent, json_out_dir=json_out_dir,
            )
        )
    return all_docs


def save_json(doc_meta: DocumentMetadata, chunks: list[Chunk], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_id = slug(doc_meta.doc_id)
    out = out_dir / f"{Path(doc_meta.source).stem}.{safe_id}.json"
    out.write_text(
        json.dumps(
            {"document": doc_meta.model_dump(), "chunks": [c.model_dump() for c in chunks]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return out


def expand_paths(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in (Path(s.strip().strip("\"'").strip()) for s in paths):
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in LOADERS)
        else:
            out.append(p)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="PDF/Markdown/TXT/HTML -> canonical JSON chunks (+ optional local Qwen metadata)")
    p.add_argument("files", nargs="+", help="Files or folders to process")
    p.add_argument("--out", default="data/processed", help="Directory for canonical JSON output + manifest.json")
    p.add_argument("--enrich-llm", action="store_true", help="Enrich metadata using local Qwen LLM")
    p.add_argument("--search", default=None, help="Run BM25 keyword search over processed chunks")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    meta_agent = MetadataAgent() if args.enrich_llm else None
    doc_agent = DocumentAgent(output_dir=args.out, metadata_agent=meta_agent)
    docs: list[Document] = []
    for f in expand_paths(args.files):
        pkg, json_path = doc_agent.process_file_to_json(f)
        print(
            f"\n{f}\n  doc_id: {pkg.document.doc_id}\n  chunks: {pkg.stats.total_chunks} "
            f"(dedup: {pkg.stats.deduplicated_chunks}, {pkg.stats.processing_ms} ms)\n  json: {json_path}"
        )
        docs += pkg.to_documents(json_path=str(json_path))

    if args.search and docs:
        print(f"\nTop BM25 matches for: {args.search!r}")
        for rank, doc in enumerate(keyword_search(docs, args.search, k=3), 1):
            m = doc.metadata
            print(f"  {rank}. {m['company']} — {m['document']} | {m['heading_path']}")
            print(f"      {m['raw_text'][:200].replace(chr(10), ' ')}...")


if __name__ == "__main__":
    main()
