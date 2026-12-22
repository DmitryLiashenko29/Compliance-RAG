"""Persistent vector and BM25 indexes for the document corpus."""
from __future__ import annotations

import json
import math
import tempfile
import re
import threading
from pathlib import Path
from typing import Any

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore
from rank_bm25 import BM25Okapi

from compliance_rag.data_agent.schemas import Chunk, DocumentMetadata, DocumentPackageJSON
from compliance_rag.llm import LLMConfigurationError, ModelResponseError, embedding_identity, get_embeddings


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _doc_lexical_tokens(doc: Document) -> list[str]:
    m = doc.metadata
    combined = (
        f"{doc.page_content} {m.get('clause', '')} "
        f"{m.get('keywords', '')} {m.get('defined_terms', '')} {m.get('questions', '')}"
    )
    return _tokenize(combined) or ["_empty_"]


class _LazyEmbeddings(Embeddings):
    """Defers creation of the configured embedding client."""

    def __init__(self, resolver) -> None:
        self._resolver = resolver

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._resolver().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._resolver().embed_query(text)


def to_documents(chunks: list[Chunk], doc_meta: DocumentMetadata) -> list[Document]:
    """Convert Chunk schemas into LangChain Documents handed to Retriever / VectorStore."""
    return [c.to_document(doc_meta) for c in chunks]


def keyword_search(docs: list[Document], query: str, k: int = 3) -> list[Document]:
    """BM25 keyword search over page_content + optional keywords/questions."""
    if not docs:
        return []

    def search_text(d: Document) -> str:
        m = d.metadata
        return f"{d.page_content}\n{m.get('keywords', '')}\n{m.get('defined_terms', '')}\n{m.get('questions', '')}"

    retriever = BM25Retriever.from_texts(
        [search_text(d) for d in docs],
        metadatas=[d.metadata for d in docs],
        preprocess_func=_tokenize,
        k=min(k, len(docs)),
    )
    by_id = {d.metadata["chunk_id"]: d for d in docs if "chunk_id" in d.metadata}
    hits = retriever.invoke(query)
    return [by_id.get(r.metadata.get("chunk_id", ""), r) for r in hits]


def index_chunks(
    chunks: list[Chunk],
    doc_meta: DocumentMetadata,
    embeddings: Embeddings | None = None,
    store: VectorStore | None = None,
) -> VectorStore:
    """Create or populate a LangChain VectorStore using the configured embeddings."""
    emb = embeddings or get_embeddings()
    vs = store or InMemoryVectorStore(emb)
    docs = to_documents(chunks, doc_meta)
    vs.add_documents(docs, ids=[d.metadata["chunk_id"] for d in docs])
    return vs


class ToSStore:
    """Persistent local store (`chunks.jsonl` + `vectorstore.json`) with Hybrid Vector + Cached BM25 RRF."""

    def __init__(
        self,
        storage_dir: str | Path = "data",
        embeddings: Embeddings | None = None,
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_path = self.storage_dir / "chunks.jsonl"
        self.vectors_path = self.storage_dir / "vectorstore.json"

        self._embeddings = embeddings
        self._lazy_embeddings = _LazyEmbeddings(lambda: self.embeddings)
        self._lock = threading.RLock()
        self.chunks: dict[str, Document] = {}
        self._tokens_by_id: dict[str, list[str]] = {}
        self._bm25_cache: dict[tuple[str | None, str | None, bool], tuple[list[str], BM25Okapi]] = {}
        self._vectorstore: InMemoryVectorStore | None = None
        self._load_chunks()
        self._dimensions: int | None = None

    @property
    def embeddings(self) -> Embeddings:
        if self._embeddings is None:
            self._embeddings = get_embeddings()
        return self._embeddings

    def _ensure_vectorstore(self) -> InMemoryVectorStore:
        if self._vectorstore is not None:
            return self._vectorstore
        vs = InMemoryVectorStore(embedding=self._lazy_embeddings)
        if self.vectors_path.exists() or self.chunks:
            try:
                payload = json.loads(self.vectors_path.read_text(encoding="utf-8"))
                dimensions = payload["embedding"]["dimensions"]
                vectors = payload["vectors"]
                compatible = (
                    payload["schema_version"] == 1
                    and payload["embedding"] == {**embedding_identity(self.embeddings), "dimensions": dimensions}
                    and vectors.keys() == self.chunks.keys()
                    and (not vectors or (type(dimensions) is int and dimensions > 0))
                    and all(entry["text"] == self.chunks[cid].page_content
                            and len(entry["vector"]) == dimensions
                            for cid, entry in vectors.items())
                )
                if not compatible:
                    raise ValueError("Incompatible index")
            except LLMConfigurationError:
                raise
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                raise LLMConfigurationError(
                    "Векторный индекс несовместим с текущей конфигурацией или создан старой версией. "
                    "Укажи новый COMPLIANCE_DATA_DIR и заново загрузи нужные документы."
                ) from None
            self._dimensions = dimensions
            for cid, entry in vectors.items():
                entry["metadata"] = self.chunks[cid].metadata
            vs.store = vectors
        self._vectorstore = vs
        return vs

    @staticmethod
    def _write_atomic(path: Path, content: str) -> None:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
            temp_path = Path(temp.name)
            try:
                temp.write(content)
                temp.close()
                temp_path.replace(path)
            finally:
                temp_path.unlink(missing_ok=True)

    def _check_vector(self, vector: list[float], dimensions: int | None) -> None:
        if not vector or (dimensions is not None and len(vector) != dimensions):
            raise ModelResponseError("Размерность эмбеддингов изменилась. Проверь модель и COMPLIANCE_DATA_DIR.")
        if not all(math.isfinite(value) for value in vector):
            raise ModelResponseError("API эмбеддингов вернул некорректный вектор.")

    def _load_chunks(self) -> None:
        if not self.chunks_path.exists():
            return
        for line in self.chunks_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            doc = Document(id=row["id"], page_content=row["page_content"], metadata=row["metadata"])
            cid = doc.metadata["chunk_id"]
            self.chunks[cid] = doc
            self._tokens_by_id[cid] = _doc_lexical_tokens(doc)

    def _save_chunks(self) -> None:
        chunks = "".join(
            json.dumps({"id": cid, "page_content": doc.page_content, "metadata": doc.metadata}, ensure_ascii=False) + "\n"
            for cid, doc in self.chunks.items()
        )
        if self._vectorstore is not None:
            payload = {
                "schema_version": 1,
                "embedding": {**embedding_identity(self.embeddings), "dimensions": self._dimensions},
                "vectors": self._vectorstore.store,
            }
            self._write_atomic(self.vectors_path, json.dumps(payload, ensure_ascii=False))
        self._write_atomic(self.chunks_path, chunks)

    def add_documents(self, docs: list[Document]) -> dict[str, Any]:
        """Add or update chunks, reusing cached embedding vectors for unchanged text."""
        if not docs:
            return {"added_chunks": 0, "reused_vectors": 0, "embedded_chunks": 0, "doc_ids": []}

        with self._lock:
            vs = self._ensure_vectorstore()
            incoming_doc_ids = {d.metadata["doc_id"] for d in docs}

            # Capture existing text -> vector map before deleting stale doc_ids
            known_vectors: dict[str, list[float]] = {}
            for entry in vs.store.values():
                if isinstance(entry, dict) and "text" in entry and "vector" in entry:
                    known_vectors[entry["text"]] = entry["vector"]

            # Prepare new vectors before replacing documents or their latest-version flags.
            fresh_docs = [doc for doc in docs if doc.page_content not in known_vectors]
            if fresh_docs:
                fresh_texts = list(dict.fromkeys(doc.page_content for doc in fresh_docs))
                vectors = self.embeddings.embed_documents(fresh_texts)
                if len(vectors) != len(fresh_texts):
                    raise ModelResponseError("API эмбеддингов вернул не все векторы.")
                dimensions = self._dimensions if self._dimensions is not None else len(vectors[0])
                for vector in vectors:
                    self._check_vector(vector, dimensions)
                self._dimensions = dimensions
                known_vectors.update(zip(fresh_texts, vectors))

            stale_cids = [cid for cid, d in self.chunks.items() if d.metadata["doc_id"] in incoming_doc_ids]
            if stale_cids:
                vs.delete(ids=stale_cids)
                for cid in stale_cids:
                    self.chunks.pop(cid, None)
                    self._tokens_by_id.pop(cid, None)

            latest_pairs = {
                (d.metadata["company"].lower(), d.metadata["document"].lower())
                for d in docs
                if d.metadata.get("is_latest")
            }
            if latest_pairs:
                for cid, existing in self.chunks.items():
                    pair = (existing.metadata["company"].lower(), existing.metadata["document"].lower())
                    if pair in latest_pairs and existing.metadata["doc_id"] not in incoming_doc_ids:
                        existing.metadata["is_latest"] = False
                        if cid in vs.store:
                            vs.store[cid]["metadata"]["is_latest"] = False

            for d in docs:
                cid = d.metadata["chunk_id"]
                self.chunks[cid] = d
                self._tokens_by_id[cid] = _doc_lexical_tokens(d)
                vs.store[cid] = {
                    "id": cid,
                    "vector": known_vectors[d.page_content],
                    "text": d.page_content,
                    "metadata": d.metadata,
                }

            self._bm25_cache.clear()
            self._save_chunks()

        return {
            "added_chunks": len(docs),
            "reused_vectors": len(docs) - len(fresh_docs),
            "embedded_chunks": len(fresh_docs),
            "doc_ids": sorted(incoming_doc_ids),
        }

    def add_package(self, pkg: DocumentPackageJSON, json_path: str | Path | None = None) -> dict[str, Any]:
        """Index a DocumentPackageJSON directly into the hybrid store."""
        docs = pkg.to_documents(json_path=str(json_path) if json_path else None)
        res = self.add_documents(docs)
        if json_path:
            res["json_path"] = str(json_path)
        return res

    def ingest_json(self, json_paths: str | Path | list[str | Path]) -> dict[str, Any]:
        """Consume one or more canonical JSON files produced by DocumentAgent."""
        paths = [json_paths] if isinstance(json_paths, (str, Path)) else list(json_paths)
        all_docs: list[Document] = []
        resolved: list[str] = []
        for p in paths:
            jp = Path(p)
            pkg = DocumentPackageJSON.load_json(jp)
            all_docs.extend(pkg.to_documents(json_path=str(jp)))
            resolved.append(str(jp))
        summary = self.add_documents(all_docs)
        summary["json_paths"] = resolved
        return summary

    def delete_document(self, doc_id: str) -> int:
        with self._lock:
            cids = [cid for cid, d in self.chunks.items() if d.metadata["doc_id"] == doc_id]
            if not cids:
                return 0
            self._ensure_vectorstore().delete(ids=cids)
            for cid in cids:
                self.chunks.pop(cid, None)
                self._tokens_by_id.pop(cid, None)
            self._bm25_cache.clear()
            self._save_chunks()
            return len(cids)

    def list_documents(self) -> list[dict[str, Any]]:
        by_doc: dict[str, dict[str, Any]] = {}
        with self._lock:
            for d in self.chunks.values():
                m = d.metadata
                did = m["doc_id"]
                if did not in by_doc:
                    by_doc[did] = {
                        "doc_id": did,
                        "company": m["company"],
                        "document": m["document"],
                        "version": m["version"],
                        "is_latest": m.get("is_latest", True),
                        "source": m.get("source", ""),
                        "json_path": m.get("json_path", ""),
                        "num_chunks": 0,
                    }
                by_doc[did]["num_chunks"] += 1
        return sorted(by_doc.values(), key=lambda x: (x["company"].lower(), x["document"].lower(), x["version"]))

    def _get_cached_bm25(
        self,
        scope_key: tuple[str | None, str | None, bool],
        candidate_ids: list[str],
    ) -> tuple[list[str], BM25Okapi]:
        cached = self._bm25_cache.get(scope_key)
        if cached is not None:
            return cached
        corpus_tokens = [self._tokens_by_id.get(cid) or ["_empty_"] for cid in candidate_ids]
        bm25 = BM25Okapi(corpus_tokens)
        self._bm25_cache[scope_key] = (candidate_ids, bm25)
        return candidate_ids, bm25

    def search(
        self,
        query: str,
        k: int = 4,
        company: str | None = None,
        doc_id: str | None = None,
        version_mode: str = "latest",
    ) -> list[dict[str, Any]]:
        """Hybrid (Vector + Cached BM25 RRF) search scoped to company/doc_id and version_mode."""
        with self._lock:
            if not self.chunks:
                return []

            company_norm = company.strip().lower() if company else None
            doc_id_norm = doc_id.strip() if doc_id else None

            def _scope_match(meta: dict[str, Any], require_latest: bool) -> bool:
                if doc_id_norm and meta["doc_id"] != doc_id_norm:
                    return False
                if company_norm and meta["company"].lower() != company_norm:
                    return False
                if require_latest and not doc_id_norm and not meta.get("is_latest", True):
                    return False
                return True

            require_latest = version_mode == "latest"
            effective_latest = require_latest
            candidate_ids = [cid for cid, d in self.chunks.items() if _scope_match(d.metadata, True)] if require_latest else [
                cid for cid, d in self.chunks.items() if _scope_match(d.metadata, False)
            ]
            if not candidate_ids and require_latest:
                effective_latest = False
                candidate_ids = [cid for cid, d in self.chunks.items() if _scope_match(d.metadata, False)]
            if not candidate_ids:
                return []

            allowed_ids = set(candidate_ids)
            vs = self._ensure_vectorstore()

            query_vector = self.embeddings.embed_query(query)
            self._check_vector(query_vector, self._dimensions)
            dense_pairs = vs.similarity_search_with_score_by_vector(
                query_vector,
                k=min(k * 2, len(candidate_ids)),
                filter=lambda d: d.metadata["chunk_id"] in allowed_ids,
            )

            scope_key = (company_norm, doc_id_norm, effective_latest)
            bm25_ids, bm25 = self._get_cached_bm25(scope_key, candidate_ids)
            q_tokens = _tokenize(query)
            if q_tokens:
                scores = bm25.get_scores(q_tokens)
                top_lex_idx = sorted(range(len(bm25_ids)), key=lambda i: scores[i], reverse=True)[: min(k * 2, len(bm25_ids))]
                lexical_ids = [bm25_ids[i] for i in top_lex_idx]
            else:
                lexical_ids = bm25_ids[: min(k * 2, len(bm25_ids))]

            rrf_scores: dict[str, float] = {}
            dense_sim: dict[str, float] = {}
            for rank, (doc, score) in enumerate(dense_pairs, start=1):
                cid = doc.metadata["chunk_id"]
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60 + rank)
                dense_sim[cid] = float(score)

            for rank, cid in enumerate(lexical_ids, start=1):
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60 + rank)

            ranked_ids = sorted(rrf_scores, key=lambda c: rrf_scores[c], reverse=True)[:k]
            hits: list[dict[str, Any]] = []
            for cid in ranked_ids:
                m = self.chunks[cid].metadata
                hits.append(
                    {
                        "chunk_id": cid,
                        "doc_id": m["doc_id"],
                        "company": m["company"],
                        "document": m["document"],
                        "version": m["version"],
                        "is_latest": m.get("is_latest", True),
                        "version_date": m.get("version_date", ""),
                        "valid_until": m.get("valid_until", ""),
                        "commit": m.get("commit", ""),
                        "clause": m["clause"],
                        "heading_path": m["heading_path"],
                        "page": m["page"],
                        "line_start": m.get("line_start", -1),
                        "line_end": m.get("line_end", -1),
                        "text": m["raw_text"],
                        "score": round(dense_sim.get(cid, rrf_scores[cid]), 3),
                    }
                )
            return hits
