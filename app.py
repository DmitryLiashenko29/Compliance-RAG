"""FastAPI web server for Compliance ToS RAG.

What for?
Provides a minimal, clean web interface where a user can:
  1. Upload an official company document (.pdf, .md, .txt) and index it locally.
  2. Select a specific company or uploaded document as the search scope.
  3. Ask compliance / ToS questions answered by the LangGraph local Qwen agent,
     with full clause citations and agent trace.
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from compliance_rag.data_agent.corpus import ingest_ota_repo
from compliance_rag.data_agent.demo_corpus import build_demo_packages
from compliance_rag.data_agent.document_agent import DocumentAgent
from compliance_rag.data_agent.embedding import ToSStore
from compliance_rag.data_agent.file_converter import LOADERS
from compliance_rag.graph import build_rag_graph

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("COMPLIANCE_DATA_DIR", str(BASE_DIR / "data")))
UPLOADS_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
STATIC_DIR = BASE_DIR / "static"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Compliance ToS RAG", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

doc_agent = DocumentAgent(output_dir=PROCESSED_DIR)
store = ToSStore(storage_dir=DATA_DIR)
_rag_graph = None


def get_graph():
    global _rag_graph
    if _rag_graph is None:
        _rag_graph = build_rag_graph(store=store)
    return _rag_graph


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    company: str | None = None
    doc_id: str | None = None
    history: list[dict[str, str]] = Field(default_factory=list)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    backend = os.getenv("LOCAL_LLM_BACKEND", "huggingface")
    default_llm = "qwen3:4b" if backend == "ollama" else "Qwen/Qwen3-4B"
    default_emb = "qwen3-embedding:0.6b" if backend == "ollama" else "Qwen/Qwen3-Embedding-0.6B"
    return {
        "backend": backend,
        "llm_model": os.getenv("LOCAL_LLM_MODEL", default_llm),
        "embed_model": os.getenv("LOCAL_EMBED_MODEL", default_emb),
    }


@app.get("/api/documents")
def list_documents() -> dict[str, Any]:
    docs = store.list_documents()
    companies = sorted({d["company"] for d in docs}, key=str.lower)
    return {"documents": docs, "companies": companies}


@app.get("/api/document-json")
def get_document_json(doc_id: str = Query(..., min_length=1)) -> JSONResponse:
    """Return the canonical DocumentAgent JSON hand-off payload for an indexed document."""
    matching_docs = [d for d in store.chunks.values() if d.metadata.get("doc_id") == doc_id]
    if not matching_docs:
        raise HTTPException(status_code=404, detail=f"Document {doc_id!r} not found.")

    saved_path = matching_docs[0].metadata.get("json_path", "")
    if saved_path and Path(saved_path).is_file():
        import json

        return JSONResponse(content=json.loads(Path(saved_path).read_text(encoding="utf-8")))

    # Fallback reconstruction for legacy documents indexed before JSON export
    matching_docs.sort(key=lambda d: d.metadata.get("chunk_index", 0))
    m0 = matching_docs[0].metadata
    return JSONResponse(
        content={
            "schema_version": "1.0",
            "document": {
                "doc_id": doc_id,
                "company": m0.get("company", ""),
                "document_name": m0.get("document", ""),
                "version": m0.get("version", ""),
                "is_latest": m0.get("is_latest", True),
                "source": m0.get("source", ""),
                "num_chunks": len(matching_docs),
            },
            "chunks": [
                {
                    "chunk_id": d.metadata.get("chunk_id", ""),
                    "clause": d.metadata.get("clause", ""),
                    "heading_path": d.metadata.get("heading_path", ""),
                    "page": d.metadata.get("page", -1),
                    "text": d.metadata.get("raw_text", d.page_content),
                }
                for d in matching_docs
            ],
        }
    )


@app.post("/api/upload")
def upload_document(
    file: UploadFile = File(...),
    company: str = Form(""),
    doc_name: str = Form(""),
    version: str = Form("v1"),
    is_latest: bool = Form(True),
) -> dict[str, Any]:
    try:
        filename = Path(file.filename or "document.txt").name
        suffix = Path(filename).suffix.lower()
        if suffix not in LOADERS:
            raise HTTPException(status_code=400, detail=f"Supported formats: {', '.join(sorted(LOADERS))}")

        company_clean = company.strip() or Path(filename).stem.split("_")[0] or "Uploaded"
        doc_clean = doc_name.strip() or Path(filename).stem
        ver_clean = version.strip() or "v1"

        dest_dir = UPLOADS_DIR / company_clean
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / f"{ver_clean}_{filename}"
        with dest_path.open("wb") as out:
            shutil.copyfileobj(file.file, out)

        pkg, json_path = doc_agent.process_file_to_json(
            dest_path,
            company=company_clean,
            doc_name=doc_clean,
            version=ver_clean,
            is_latest=is_latest,
            force=True,
        )
        if not pkg.chunks:
            raise HTTPException(status_code=400, detail="No readable text found in uploaded document.")

        summary = store.add_package(pkg, json_path=json_path)
        return {
            "status": "ok",
            "company": company_clean,
            "document": doc_clean,
            "version": ver_clean,
            "json_path": str(json_path),
            "stats": pkg.stats.model_dump(),
            **summary,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logging.exception("Error in /api/upload")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


@app.post("/api/seed-demo")
def seed_demo() -> dict[str, Any]:
    try:
        packages = build_demo_packages(doc_agent)
        json_paths = [jp for _, jp in packages]
        summary = store.ingest_json(json_paths)
        return {"status": "ok", **summary}
    except HTTPException:
        raise
    except Exception as exc:
        logging.exception("Error in /api/seed-demo")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


@app.delete("/api/documents/{doc_id:path}")
def remove_document(doc_id: str) -> dict[str, Any]:
    removed = store.delete_document(doc_id)
    if removed == 0:
        raise HTTPException(status_code=404, detail=f"Document {doc_id!r} not found.")
    return {"status": "ok", "removed_chunks": removed}


@app.post("/api/ask")
def ask_question(req: AskRequest) -> dict[str, Any]:
    try:
        graph = get_graph()
        result = graph.invoke(
            {
                "question": req.question.strip(),
                "company": req.company or None,
                "doc_id": req.doc_id or None,
                "history": req.history,
            }
        )
        return {
            "answer": result.get("answer", ""),
            "plan_steps": result.get("plan_steps", []),
            "sub_queries": result.get("sub_queries", []),
            "version_mode": result.get("version_mode", "latest"),
            "critic_decision": result.get("critic_decision", "pass"),
            "critic_reason": result.get("critic_reason", ""),
            "version_relation": result.get("version_relation", "none"),
            "attempts": result.get("attempts", 1),
            "sources": result.get("evidence", []),
        }
    except HTTPException:
        raise
    except Exception as exc:
        logging.exception("Error in /api/ask")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Compliance ToS RAG Web Server & Corpus Loader")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ingest-dir", help="Pre-index a folder of ToS files before starting")
    parser.add_argument("--ingest-ota", help="Pre-index an OpenTermsArchive pga-versions git clone")
    parser.add_argument("--services", nargs="*", help="Filter OpenTermsArchive services (e.g. Reddit YouTube)")
    parser.add_argument("--seed-demo", action="store_true", help="Seed sample Reddit & YouTube ToS corpus")
    args = parser.parse_args()

    if args.seed_demo:
        print("[Compliance RAG] Seeding demo Reddit & YouTube ToS corpus (JSON + index)...", flush=True)
        packages = build_demo_packages(doc_agent)
        info = store.ingest_json([jp for _, jp in packages])
        print(f"Seeded demo ToS corpus: {info['added_chunks']} chunks ({info['doc_ids']})", flush=True)

    if args.ingest_dir:
        packages = doc_agent.process_directory_to_json(args.ingest_dir)
        info = store.ingest_json([jp for _, jp in packages])
        print(f"Indexed folder {args.ingest_dir}: {info['added_chunks']} chunks")

    if args.ingest_ota:
        chunks = ingest_ota_repo(args.ingest_ota, services=args.services)
        info = store.add_documents(chunks)
        print(f"Indexed OpenTermsArchive repo: {info['added_chunks']} chunks")

    import uvicorn

    print(f"\nStarting Compliance ToS RAG on http://{args.host}:{args.port}")
    print("Tip (Google Colab): from google.colab import output; output.serve_kernel_port_as_window(8000)")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
