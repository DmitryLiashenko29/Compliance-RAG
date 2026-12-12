# Compliance ToS RAG — Modular Local Qwen + LangGraph Architecture

A modular **Terms-of-Service & Official Policy RAG Agent** organized into clearly separated subpackages (matching each team role and original file division), unified on **LangChain + LangGraph** and powered exclusively by a **local lightweight Qwen model** (Google Colab or local GPU/CPU) with a simple web UI.

---

## 1. Folder & File Navigation Guide

```text
Compliance-RAG-main/
├── app.py                                      # FastAPI web server + CLI corpus pre-loader
├── static/index.html                           # Web UI: upload ToS (.pdf/.md/.txt/.html), inspect JSON, Q&A + trace
├── requirements.txt                            # Python 3.12 / 3.13 & Google Colab dependencies
├── data/                                       # Persistent local storage
│   ├── uploads/                                # Raw uploaded official company documents
│   ├── processed/                              # Canonical JSON hand-off files + manifest.json from DocumentAgent
│   ├── chunks.jsonl                            # Indexed chunks
│   └── vectorstore.json                        # Cached local embeddings
├── compliance_rag/
│   ├── llm.py                                  # Shared local Qwen LLM & Qwen3-Embedding-0.6B (HuggingFace / Ollama)
│   ├── graph.py                                # LangGraph StateGraph orchestrating the 4 separated agents
│   │
│   ├── data_agent/                             # [Part 1: Document Agent, Legal Chunker & Indexing]
│   │   ├── schemas.py                          # ChunkingConfig, LoadedFile, DocumentMetadata, Chunk, DocumentPackageJSON
│   │   ├── file_converter.py                   # PDF (pymupdf4llm) / MD / TXT / HTML loader + header/footer & clause parser
│   │   ├── chunker.py                          # LegalChunker: UTF-8 BPE tokens, tables, lists, dedup, legal features
│   │   ├── document_agent.py                   # DocumentAgent: processes files -> cached JSON files + manifest.json
│   │   ├── metadata.py                         # Deterministic metadata + optional local-Qwen MetadataAgent
│   │   ├── embedding.py                        # ToSStore: lazy embeddings, vector reuse, cached BM25Okapi, ingest_json()
│   │   ├── pipeline.py                         # Single file / folder ingestion helpers + CLI
│   │   ├── corpus.py                           # OpenTermsArchive (pga-versions) git history & section diff CLI
│   │   └── demo_corpus.py                      # Built-in Reddit (R1/R2) & YouTube (Y1/Y2) benchmark corpus
│   │
│   ├── planner_agent/                          # [Part 2a: Query Decomposition & History Resolution]
│   │   └── planner_agent.py                    # PlannerAgent: DAG validation, _topo_sort, version_mode ("latest"|"all")
│   │
│   ├── retriever_agent/                        # [Part 2b: Version Routing & Hybrid Retrieval]
│   │   ├── retriever_agent.py                  # RetrieverAgent (+ RetrieverAgent.from_json(path), min_score filter)
│   │   ├── baseline_rag.py                     # Non-agentic baseline RAG on local Qwen for evaluation comparison
│   │   └── calibrate.py                        # Similarity threshold calibration script on local embeddings
│   │
│   ├── critic_agent/                           # [Part 3a: Sufficiency & Version Critic]
│   │   ├── critic_agent.py                     # CriticAgent + CriticVerdict (pass | search_more | clarify | insufficient)
│   │   ├── benchmark.json                      # 30 benchmark questions & 12 Critic test cases
│   │   └── benchmark_runner.py                 # Evaluates CriticAgent on critic_agent/benchmark.json critic_cases
│   │
│   └── answer_agent/                           # [Part 3b: Grounded Cited Answer Synthesis]
│       └── answer_agent.py                     # AnswerAgent: strictly grounded answer with [1], [2] clause citations
└── tests/
    └── test_pipeline.py                        # Full test suite covering every separated module, JSON hand-off & Web API
```

---

## 2. Document Agent JSON Hand-Off Contract

Whenever a document is processed via `DocumentAgent`, `python -m compliance_rag.data_agent.pipeline`, or Web UI upload (`POST /api/upload`), the Document Agent writes a canonical JSON file to `data/processed/<company>/<document>__<version>.json` and registers it in `data/processed/manifest.json`:

```json
{
  "schema_version": "1.0",
  "document": { "doc_id": "...", "company": "...", "version": "...", "is_latest": true, "..." : "..." },
  "stats": { "total_sections": 8, "total_chunks": 10, "estimated_tokens": 1820, "deduplicated_chunks": 0, "processing_ms": 4.5 },
  "chunks": [
    {
      "chunk_id": "...",
      "prev_chunk_id": null,
      "next_chunk_id": "...",
      "clause": "4.2",
      "heading_path": ["Terms of Service", "4.2 Refunds"],
      "line_start": 12,
      "line_end": 18,
      "defined_terms": ["Service"],
      "cross_references": ["Section 2.1"],
      "keywords": ["refund", "days", "purchase"],
      "content_type": "pricing",
      "text": "..."
    }
  ]
}
```

Downstream agents consume these JSON files directly:
- `ToSStore.ingest_json(json_path)`
- `RetrieverAgent.from_json(json_path)`
- Web UI / API: `GET /api/document-json?doc_id=<doc_id>`

---

## 3. Run Locally (Python 3.12 `.venv`)

```powershell
# Optional: pick Qwen/Qwen3-4B (default), Qwen/Qwen3-1.7B, or Qwen/Qwen3-0.6B
$env:LOCAL_LLM_MODEL = "Qwen/Qwen3-1.7B"

# Start the web server (instant startup; downloads embeddings/LLM on first use if not cached)
.\.venv\Scripts\python.exe app.py

# Or process files directly into canonical JSON files via DocumentAgent CLI:
.\.venv\Scripts\python.exe -m compliance_rag.data_agent.pipeline path\to\terms.pdf --out data\processed
```

Open **http://127.0.0.1:8000** in your browser.

---

## 4. Run on Google Colab (T4 GPU)

```python
!pip install -q -r requirements.txt

import os, subprocess, time
os.environ["LOCAL_LLM_BACKEND"] = "huggingface"
os.environ["LOCAL_LLM_MODEL"] = "Qwen/Qwen3-4B"          # or "Qwen/Qwen3-1.7B"
os.environ["LOCAL_EMBED_MODEL"] = "Qwen/Qwen3-Embedding-0.6B"

subprocess.Popen(["python", "app.py", "--host", "0.0.0.0", "--port", "8000", "--seed-demo"])
time.sleep(3)

from google.colab import output
output.serve_kernel_port_as_window(8000)
```
