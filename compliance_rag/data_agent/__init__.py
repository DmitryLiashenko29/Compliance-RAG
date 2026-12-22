"""Part 1: Document Ingestion & Indexing subpackage (`data_agent`)."""
from compliance_rag.data_agent.chunker import LegalChunker, chunk_document, estimate_tokens, find_clause
from compliance_rag.data_agent.corpus import ingest_ota_repo
from compliance_rag.data_agent.demo_corpus import build_demo_documents, build_demo_packages
from compliance_rag.data_agent.document_agent import DocumentAgent
from compliance_rag.data_agent.embedding import ToSStore, index_chunks, keyword_search, to_documents
from compliance_rag.data_agent.file_converter import html_to_markdown, load_document, load_markdown_string
from compliance_rag.data_agent.metadata import MetadataAgent, build_document_metadata, build_fast_metadata
from compliance_rag.data_agent.pipeline import (
    ingest_directory,
    ingest_file,
    ingest_text,
    process_file,
    process_file_to_json,
)
from compliance_rag.data_agent.schemas import (
    Chunk,
    ChunkingConfig,
    DocumentMetadata,
    DocumentPackageJSON,
    IngestionStats,
    LoadedFile,
)

__all__ = [
    "Chunk",
    "ChunkingConfig",
    "DocumentAgent",
    "DocumentMetadata",
    "DocumentPackageJSON",
    "IngestionStats",
    "LegalChunker",
    "LoadedFile",
    "MetadataAgent",
    "ToSStore",
    "build_demo_documents",
    "build_demo_packages",
    "build_document_metadata",
    "build_fast_metadata",
    "chunk_document",
    "estimate_tokens",
    "find_clause",
    "html_to_markdown",
    "index_chunks",
    "ingest_directory",
    "ingest_file",
    "ingest_ota_repo",
    "ingest_text",
    "keyword_search",
    "load_document",
    "load_markdown_string",
    "process_file",
    "process_file_to_json",
    "to_documents",
]
