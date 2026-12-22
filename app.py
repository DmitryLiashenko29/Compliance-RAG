"""FastAPI web server for Compliance ToS RAG.


What for?
Provides a minimal, clean web interface where a user can:
  1. Upload an official company document (.pdf, .md, .txt) and index it locally.
  2. Select a specific company or uploaded document as the search scope.
  3. Ask compliance / ToS questions answered by the LangGraph agents,
     with full clause citations and agent trace.
"""
from __future__ import annotations

import argparse
import atexit
import logging
import os
import platform
import re
import shutil
import stat
import subprocess
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from openai import APIConnectionError, APIStatusError, APITimeoutError
from pydantic import BaseModel, Field, field_validator
try:
    from pymupdf import EmptyFileError, FileDataError
    _PDF_ERRORS: tuple[type[Exception], ...] = (EmptyFileError, FileDataError)
except ImportError:
    _PDF_ERRORS = ()

from compliance_rag.data_agent.corpus import ingest_ota_repo
from compliance_rag.data_agent.demo_corpus import build_demo_packages
from compliance_rag.data_agent.document_agent import DocumentAgent
from compliance_rag.data_agent.embedding import ToSStore
from compliance_rag.data_agent.file_converter import LOADERS
from compliance_rag.graph import build_rag_graph
from compliance_rag.llm import (
    LLMConfigurationError,
    chat_backend,
    chat_model_name,
    embedding_backend,
    embedding_model_name,
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
DATA_DIR = Path(os.getenv("COMPLIANCE_DATA_DIR", str(BASE_DIR / "data")))
UPLOADS_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
STATIC_DIR = BASE_DIR / "static"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Compliance ToS RAG", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Keep document uploads & demo seeding fast on Colab/CPU by default.
# Set DOCUMENT_AGENT_USE_LLM=1 to enable per-chunk LLM enrichment during upload.
doc_agent = DocumentAgent(
    output_dir=PROCESSED_DIR,
    compute_embeddings=False,  # ToSStore creates the searchable vectors.
    use_llm=os.getenv("DOCUMENT_AGENT_USE_LLM", "").strip().lower() in {"1", "true", "yes"},
)
store = ToSStore(storage_dir=DATA_DIR)
_rag_graph = None


def get_graph():
    global _rag_graph
    if _rag_graph is None:
        _rag_graph = build_rag_graph(store=store)
    return _rag_graph


_FALLBACK_RU_ANSWER = (
    "Не удалось сформировать итоговый ответ. Пожалуйста, уточните вопрос или повторите запрос."
)
_PAIRED_THINK_RE = re.compile(
    r"<(?:think|thinking|thought|reasoning)>.*?</(?:think|thinking|thought|reasoning)>",
    re.DOTALL | re.IGNORECASE,
)
_CLOSE_THINK_RE = re.compile(r"</(?:think|thinking|thought|reasoning)>", re.IGNORECASE)
_OPEN_THINK_RE = re.compile(r"<(?:think|thinking|thought|reasoning)>", re.IGNORECASE)
_THINK_HEADER_RE = re.compile(
    r"^\s*(?:\*\*|#{1,4}\s*)?(?:Thinking Process|Thought Process|Reasoning Process|Chain of Thought|Internal Reasoning|Thinking|Reasoning)\s*:?\*{0,2}\s*(?:\r?\n|$)",
    re.IGNORECASE,
)
_ANSWER_DELIM_RE = re.compile(
    r"(?:^|\r?\n)\s*(?:\*\*|#{1,4}\s*)?(?:Final Answer|Final Response|Answer|Response|Итоговый ответ|Ответ)\s*:?\*{0,2}\s*(?:\r?\n|\s+)",
    re.IGNORECASE,
)
_META_STEP_RE = re.compile(
    r"^\s*(?:(?:\d+\.|[-*•])\s*(?:\*\*)?(?:Analyze|Understand|Identify|Check|Review|Examine|Evaluate|Draft|Formulate|Synthesize|Verify|Note|Constraint|Rule|Question|Context|Evidence|Step|Input|Goal|Task|Plan|Language|Citation|Tone|Output)\b|"
    r"(?:Let me|Let's|The user|User is asking|User asks|Based on the|According to the instructions|I need to|I should|I will|Wait,|First,|Next,|Now,|Okay,|Looking at|Reviewing|Checking)\b)",
    re.IGNORECASE,
)


def sanitize_answer_output(text: Any) -> str:
    """Strip LLM thinking/reasoning blocks from web answers without touching normal replies."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    if not text.strip():
        return ""

    cleaned = text
    had_thinking = False

    # 1. Remove paired <think>...</think> and variant tags
    new_cleaned, count = _PAIRED_THINK_RE.subn("", cleaned)
    if count > 0:
        had_thinking = True
        cleaned = new_cleaned

    # 2. Handle orphan closing tags (e.g. prompt already ended with <think>)
    close_matches = list(_CLOSE_THINK_RE.finditer(cleaned))
    if close_matches:
        had_thinking = True
        cleaned = cleaned[close_matches[-1].end() :]

    # 3. Handle unclosed opening tags (truncated mid-thinking)
    open_match = _OPEN_THINK_RE.search(cleaned)
    if open_match:
        had_thinking = True
        cleaned = cleaned[: open_match.start()]

    # 4. Handle untagged "Thinking Process:" / "Reasoning:" preambles
    header_match = _THINK_HEADER_RE.match(cleaned)
    if header_match:
        had_thinking = True
        body = cleaned[header_match.end() :]
        delim_matches = list(_ANSWER_DELIM_RE.finditer(body))
        if delim_matches:
            cleaned = body[delim_matches[-1].end() :]
        else:
            paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n", body) if p.strip()]
            idx = 0
            while idx < len(paragraphs) and _META_STEP_RE.match(paragraphs[idx]):
                idx += 1
            cleaned = "\n\n".join(paragraphs[idx:]) if idx < len(paragraphs) else ""

    if had_thinking:
        cleaned = re.sub(r"^\s*---+\s*", "", cleaned)
        cleaned = re.sub(
            r"^\s*(?:\*\*|#{1,4}\s*)?(?:Final Answer|Final Response|Answer|Итоговый ответ|Ответ)\s*:\*{0,2}\s*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )

    cleaned = cleaned.strip()
    if had_thinking and not cleaned:
        return _FALLBACK_RU_ANSWER
    return cleaned


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    company: str | None = None
    doc_id: str | None = None
    history: list[dict[str, str]] = Field(default_factory=list)

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


@app.get("/")
def index() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    backend = chat_backend()
    embed_backend = embedding_backend()
    return {
        "backend": f"{backend} (embed: {embed_backend})" if embed_backend != backend else backend,
        "llm_model": chat_model_name(backend) or "Не настроена",
        "embed_model": embedding_model_name(embed_backend),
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
        raise HTTPException(status_code=404, detail=f"Документ {doc_id!r} не найден.")

    saved_path = matching_docs[0].metadata.get("json_path", "")
    candidate_path = Path(saved_path) if saved_path else None
    if not (candidate_path and candidate_path.is_file()):
        # Resolve relative to local PROCESSED_DIR when data/ was moved across machines/OS (e.g. Windows -> Colab Linux).
        m0_path = matching_docs[0].metadata
        local_candidate = doc_agent._target_json_path(
            m0_path.get("company", ""),
            m0_path.get("document", ""),
            m0_path.get("version", ""),
        )
        if local_candidate.is_file():
            candidate_path = local_candidate
    if candidate_path and candidate_path.is_file():
        import json

        return JSONResponse(content=json.loads(candidate_path.read_text(encoding="utf-8")))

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
            raise HTTPException(status_code=400, detail=f"Поддерживаемые форматы: {', '.join(sorted(LOADERS))}")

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
            raise HTTPException(status_code=400, detail="В загруженном документе не удалось извлечь читаемый текст.")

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
    except _PDF_ERRORS as exc:
        raise HTTPException(
            status_code=400,
            detail="Не удалось прочитать PDF. Проверьте, что файл открывается, или загрузите текстовую версию.",
        ) from exc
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
        raise HTTPException(status_code=404, detail=f"Документ {doc_id!r} не найден.")
    return {"status": "ok", "removed_chunks": removed}


_ASK_JOB_TTL_SECONDS = 900.0
_ask_jobs: dict[str, dict[str, Any]] = {}
_ask_jobs_lock = threading.Lock()


def _prune_ask_jobs() -> None:
    now = time.monotonic()
    expired = [
        jid for jid, info in _ask_jobs.items()
        if now - info.get("created_at", now) > _ASK_JOB_TTL_SECONDS
    ]
    for jid in expired:
        _ask_jobs.pop(jid, None)


def _format_exception_detail(exc: Exception) -> str:
    """Convert raw HTML / proxy timeout exceptions into clean Russian messages."""
    if isinstance(exc, LLMConfigurationError):
        return str(exc)
    if isinstance(exc, APITimeoutError):
        return "API модели не успел ответить. Попробуй повторить запрос."
    if isinstance(exc, APIConnectionError):
        return "Не удалось подключиться к API модели. Проверь LLM_BASE_URL и подключение."
    if isinstance(exc, APIStatusError):
        hints = {
            401: "Проверь LLM_API_KEY.",
            402: "Проверь доступ к модели и баланс провайдера.",
            403: "Проверь доступ ключа к модели.",
            404: "Проверь LLM_BASE_URL и LOCAL_LLM_MODEL.",
            429: "Достигнут лимит запросов. Попробуй позже.",
        }
        hint = hints.get(exc.status_code, "Проверь настройки и состояние провайдера.")
        return f"API модели вернул HTTP {exc.status_code}. {hint}"
    raw = str(exc or "")
    low = raw.lower()
    is_html = "<!doctype html" in low or "<html" in low
    if "1033" in low or "tunnel_error" in low or "status code: 530" in low:
        return "Туннель Ollama (Colab) отключён или URL устарел (Error 1033). Скопируйте новый URL из Colab и перезапустите app.py."
    if is_html and ("524" in low or "504" in low or "timeout" in low):
        return "Превышено время ожидания ответа от модели (тайм-аут). Попробуйте повторить запрос."
    if is_html and ("502" in low or "503" in low):
        return "Сервер модели временно недоступен (ошибка шлюза). Попробуйте через несколько секунд."
    if is_html:
        return "Сервер модели вернул некорректный ответ (HTML). Попробуйте повторить запрос."
    return f"{type(exc).__name__}: {exc}"


_CITATION_RE = re.compile(r"\[([0-9]+)\]")


def _answer_for_chat(result: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    answer = sanitize_answer_output(result.get("answer", ""))
    if not answer:
        return _FALLBACK_RU_ANSWER, []

    confirmed_ids = set(result.get("confirmed_evidence_ids", []))
    allowed = {
        str(index): hit for index, hit in enumerate(result.get("evidence", []), 1)
        if hit.get("chunk_id") in confirmed_ids
    }
    # Clarification and no-evidence responses are authored by the application.
    if result.get("critic_decision") == "clarify" or not allowed:
        return answer, []

    cited = list(dict.fromkeys(_CITATION_RE.findall(answer)))
    if (
        not cited
        or any(index not in allowed for index in cited)
        or not re.search(r"[^\W_]", _CITATION_RE.sub("", answer))
    ):
        return _FALLBACK_RU_ANSWER, []

    display_numbers = {index: new_number for new_number, index in enumerate(cited, 1)}
    answer = _CITATION_RE.sub(lambda match: f"[{display_numbers[match[1]]}]", answer)
    return answer, [allowed[index] for index in cited]


def _execute_ask(req: AskRequest) -> dict[str, Any]:
    graph = get_graph()
    result = graph.invoke(
        {
            "question": req.question.strip(),
            "company": req.company or None,
            "doc_id": req.doc_id or None,
            "history": req.history,
        }
    )
    answer, sources = _answer_for_chat(result)
    return {
        "answer": answer,
        "plan_steps": result.get("plan_steps", []),
        "sub_queries": result.get("sub_queries", []),
        "version_mode": result.get("version_mode", "latest"),
        "critic_decision": result.get("critic_decision", "pass"),
        "critic_reason": result.get("critic_reason", ""),
        "confirmed_evidence_ids": result.get("confirmed_evidence_ids", []),
        "confirmed_parts": result.get("confirmed_parts", []),
        "missing_info": result.get("missing_info", ""),
        "missing_step_ids": result.get("missing_step_ids", []),
        "clarification_question": result.get("clarification_question", ""),
        "critic_trace": result.get("critic_trace", []),
        "version_relation": result.get("version_relation", "none"),
        "attempts": result.get("attempts", 1),
        "sources": sources,
    }


@app.post("/api/ask")
def ask_question(req: AskRequest) -> dict[str, Any]:
    try:
        return _execute_ask(req)
    except HTTPException:
        raise
    except Exception as exc:
        logging.exception("Error in /api/ask")
        raise HTTPException(status_code=500, detail=_format_exception_detail(exc)) from exc


@app.post("/api/ask-async")
def start_ask_job(req: AskRequest) -> dict[str, Any]:
    job_id = uuid.uuid4().hex
    with _ask_jobs_lock:
        _prune_ask_jobs()
        _ask_jobs[job_id] = {"status": "running", "created_at": time.monotonic()}

    def _worker() -> None:
        try:
            payload = _execute_ask(req)
            with _ask_jobs_lock:
                _ask_jobs[job_id] = {
                    "status": "done",
                    "result": payload,
                    "created_at": time.monotonic(),
                }
        except Exception as exc:
            logging.exception("Error in /api/ask-async worker")
            with _ask_jobs_lock:
                _ask_jobs[job_id] = {
                    "status": "error",
                    "detail": _format_exception_detail(exc),
                    "created_at": time.monotonic(),
                }

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id, "status": "running"}


@app.get("/api/ask-status/{job_id}")
def get_ask_status(job_id: str) -> dict[str, Any]:
    with _ask_jobs_lock:
        _prune_ask_jobs()
        job = _ask_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Запрос не найден или устарел.")
        status = job.get("status", "running")
        if status == "done":
            return {"status": "done", "result": job["result"]}
        if status == "error":
            return {"status": "error", "detail": job.get("detail", "Не удалось получить ответ.")}
        return {"status": "running"}


def _ensure_cloudflared() -> str:
    """Locate cloudflared on PATH or download it once into data/bin/."""
    found = shutil.which("cloudflared")
    if found:
        return found

    bin_dir = DATA_DIR / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    is_win = platform.system().lower() == "windows"
    exe_name = "cloudflared.exe" if is_win else "cloudflared"
    target = bin_dir / exe_name
    if target.is_file():
        return str(target)

    url = (
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
        if is_win
        else "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    )
    print(f"[Share] Downloading cloudflared from {url}...", flush=True)
    urllib.request.urlretrieve(url, str(target))
    if not is_win:
        target.chmod(target.stat().st_mode | stat.S_IEXEC)
    return str(target)


def _start_cloudflare_tunnel(port: int) -> None:
    """Expose local FastAPI port via a temporary public trycloudflare.com HTTPS URL."""
    exe = _ensure_cloudflared()
    proc = subprocess.Popen(
        [exe, "tunnel", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    atexit.register(lambda: proc.terminate() if proc.poll() is None else None)

    url_re = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")

    def _watch() -> None:
        assert proc.stdout is not None
        announced = False
        for line in proc.stdout:
            if not announced:
                m = url_re.search(line)
                if m:
                    announced = True
                    public_url = m.group(0)
                    print(
                        "\n" + "=" * 62 + "\n"
                        f"  PUBLIC SHARE URL (Team / Defense):\n  {public_url}\n"
                        + "=" * 62 + "\n",
                        flush=True,
                    )

    threading.Thread(target=_watch, daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compliance ToS RAG Web Server & Corpus Loader")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ingest-dir", help="Pre-index a folder of ToS files before starting")
    parser.add_argument("--ingest-ota", help="Pre-index an OpenTermsArchive pga-versions git clone")
    parser.add_argument("--services", nargs="*", help="Filter OpenTermsArchive services (e.g. Reddit YouTube)")
    parser.add_argument("--seed-demo", action="store_true", help="Seed sample Reddit & YouTube ToS corpus")
    parser.add_argument("--share", action="store_true", help="Open a public Cloudflare Quick Tunnel URL for team/defense")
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

    if args.share:
        _start_cloudflare_tunnel(args.port)

    import uvicorn

    print(f"\nStarting Compliance ToS RAG on http://{args.host}:{args.port}", flush=True)
    print("Tip (Google Colab): from google.colab import output; output.serve_kernel_port_as_window(8000)")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
