# Compliance ToS RAG — Modular Local Qwen + LangGraph Architecture

A modular **Terms-of-Service & Official Policy RAG Agent** organized into clearly separated subpackages (matching each team role and original file division), unified on **LangChain + LangGraph** and using an **OpenAI-compatible endpoint or local model** (Google Colab or local GPU/CPU) with a simple web UI.

---

## 1. Architecture Overview

```mermaid
flowchart TD
    DOCS["Official Policies (.pdf / .md / .txt / .html)"] --> DA["Data Agent (LegalChunker + Metadata)"]
    DA --> JSON["Canonical JSON + manifest.json"]
    JSON --> IDX["ToSStore Index (Vectorstore + Cached BM25Okapi)"]

    Q["User Compliance Question"] --> P["Planner Agent (DAG Decomposition + version_mode)"]
    P --> R["Retriever Agent (Hybrid Vector + BM25 RRF + Version Router)"]
    IDX --> R
    R --> C["Critic Agent (Sufficiency & Version Conflict Check)"]
    C -->|"search_more (attempts < 2)"| R
    C -->|"pass / clarify / insufficient"| A["Answer Agent (Grounded Synthesis + [1], [2] Citations)"]
    A --> OUT["Cited Answer & Version Audit"]
```

---

### Critic checks

The [Critic](compliance_rag/critic_agent/critic_agent.py) audits evidence before synthesis. It receives
the question, recent dialogue, lookup plan, retrieval scope and document excerpts. The model
evaluates meaning, exceptions and conflicts. Python validates the verdict, step coverage, citation
IDs and explicit edition tags (R1/Y2/v3 or full commit SHA). A comparison requires two editions
of the same document. Metadata alone cannot prove that a statement is true.

The graph preserves the original citation numbers and filters the answer context by confirmed IDs.
It allows one extra lookup, retaining company and document filters. An unresolved conflict blocks
a definitive answer. A clarification is shown directly to the user. Both chat endpoints return
`confirmed_parts`, `missing_info`, `missing_step_ids`, `clarification_question` and `critic_trace`
(decisions, follow-up queries and per-attempt timings).

```bash
# Resolve all 12 fixed inputs offline, without calling a model
python -m compliance_rag.critic_agent.benchmark_runner

# Use the model configured in .env (see section 5)
python -m compliance_rag.critic_agent.benchmark_runner --run --output critic-report.json
```

The default corpus contains abridged demo sections. For the original ranges, add
`--evidence path/to/source_evidence.json`. This local export uses the benchmark's
`sources` and `evidence` arrays with an additional `text` string for each range.
The runner checks the source ID, commit and line numbers. It stops on missing IDs.
Reports separate decisions, version relations, false passes and false blocks.
Offline mocks exercise routing only. The 12 cases contain no verified irreconcilable conflict,
so conflict recall needs separate labels.

## 2. Folder & File Navigation Guide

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
│   │   └── calibrate.py                        # Threshold calibration sweep (0.10..0.90) -> eval/results/calibration.json
│   │
│   ├── critic_agent/                           # [Part 3a: Sufficiency & Version Critic]
│   │   ├── critic_agent.py                     # CriticAgent + CriticVerdict (pass | search_more | clarify | insufficient)
│   │   ├── benchmark.json                      # 30 benchmark questions & 12 Critic test cases
│   │   └── benchmark_runner.py                 # Evaluates CriticAgent on critic_agent/benchmark.json critic_cases
│   │
│   └── answer_agent/                           # [Part 3b: Grounded Cited Answer Synthesis]
│       └── answer_agent.py                     # AnswerAgent: strictly grounded answer with [1], [2] clause citations
├── eval/                                       # Evaluation, benchmarks & failure analysis
│   ├── metrics.py                              # Retrieval, span, citation, faithfulness, conflict & abstention metrics
│   ├── run_evaluation.py                       # 3-way ablation runner -> summary.json, per_question.csv, metrics_table.md, failure_analysis.md
│   ├── run_legalbench_rag.py                   # LegalBench-RAG-mini (PrivacyQA) span-level evaluator vs paper baselines
│   └── results/                                # Evaluation artifacts & calibration curve
└── tests/
    ├── test_pipeline.py                        # End-to-end pipeline, JSON hand-off & Web API tests
    ├── test_metrics.py                         # Unit tests for every metric in eval/metrics.py (offline)
    └── test_agents.py                          # Unit tests for Planner/Critic/Router, calibration & 3-way smoke test (offline)
```

---

## 3. Quickstart & Reproducibility

```bash
# Install dependencies
pip install -r requirements.txt

# Run tests
python -m unittest discover -s tests -v
pytest -v

# Calibrate similarity/abstention threshold
python -m compliance_rag.retriever_agent.calibrate --apply

# Run 3-way ablation evaluation
python -m eval.run_evaluation --modes baseline no_critic full_agentic --dataset compliance_rag/critic_agent/benchmark.json --output-dir eval/results --seed 42
python -m eval.run_evaluation --modes baseline no_critic full_agentic --limit 5 --offline-mock --embeddings hash

# Run LegalBench-RAG-mini (PrivacyQA) evaluation
python -m eval.run_legalbench_rag
python -m eval.run_legalbench_rag --fixture --embeddings hash

# Launch web demo
python app.py
```

Generated artifacts in `eval/results/`:
- `summary.json` — aggregate metrics per mode and per question category
- `per_question.csv` — row-by-row predictions, retrieved chunks, citations, scores, latency, and errors
- `metrics_table.md` — `Baseline` vs `No Critic` vs `Full Agentic` vs `KP1 Target` (+ `LegalBench-RAG PrivacyQA` vs published baselines from `arxiv:2408.10343`)
- `failure_analysis.md` — top 10 worst-performing / failed queries categorized with the Isaacus Legal RAG Bench taxonomy (`Retrieval Failure`, `Reasoning / Conflict Failure`, `Hallucination / Citation Error`, `False Refusal / Missed Abstention`)
- `calibration.json` — abstention P/R/F1 threshold sweep curve and optimal threshold

---

## 4. Document Agent JSON Hand-Off Contract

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

## 5. Run the web app with a chat API (Python 3.12)

Create `.env` next to `app.py` and fill in the API URL, model ID, and key from your provider. This example uses a standard OpenAI-compatible endpoint.

```dotenv
LOCAL_LLM_BACKEND=openai_compatible
LLM_BASE_URL=https://openrouter.ai/api/v1
LOCAL_LLM_MODEL=openai/gpt-4.1-mini
LLM_API_KEY=
```

With the virtual environment active and dependencies installed, run `python app.py` and open [the local web app](http://127.0.0.1:8000). Restart the server after changing `.env`. Environment variables exported in the shell take precedence.

Chat requests send the question and relevant document excerpts to the configured provider. Document retrieval still uses `Qwen/Qwen3-Embedding-0.6B` locally and reuses the existing vector index. The embedding model is downloaded on first use if it is missing from the cache.

For local generation, set `LOCAL_LLM_BACKEND=huggingface` and `LOCAL_LLM_MODEL=Qwen/Qwen3-4B`. The Ollama configuration below continues to work.

### Share Public Link (Team / Defense)

Add `--share` (or run `.\share_public.ps1`) to automatically open a temporary public `https://....trycloudflare.com` URL that teammates and your professor can open in any browser:

```powershell
# Option 1: Using local Ollama on your PC
.\share_public.ps1

# Option 2: Using a Colab Ollama tunnel URL
.\share_public.ps1 -OllamaUrl "https://YOUR-COLAB-TUNNEL.trycloudflare.com"

# Option 3: Direct Python command (works on Windows PC and Google Colab!)
.\.venv\Scripts\python.exe app.py --share
```

---

## 6. Run on Google Colab (T4 / L4 / A100 GPU)

By default `LOCAL_LLM_BACKEND=huggingface` (`Qwen/Qwen3-4B` + `Qwen/Qwen3-Embedding-0.6B`), so Colab works out-of-the-box without a `.env` file:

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

To run the full benchmark suite on Colab GPU:

```python
# 1. Calibrate abstention threshold
!python -m compliance_rag.retriever_agent.calibrate --apply

# 2. Run 3-way ablation benchmark (30 questions: baseline vs no_critic vs full_agentic)
!python -m eval.run_evaluation --modes baseline no_critic full_agentic --dataset compliance_rag/critic_agent/benchmark.json --output-dir eval/results --seed 42

# 3. Run Critic standalone benchmark (12 cases)
!python -m compliance_rag.critic_agent.benchmark_runner --run --output eval/results/critic_report.json

# 4. Run LegalBench-RAG-mini (PrivacyQA)
!python -m eval.run_legalbench_rag
```

---

## 7. Latest Benchmark Metrics (Colab L4 — `qwen3:30b-a3b` + `qwen3-embedding:0.6b`)

- **Dataset:** `compliance_rag/critic_agent/benchmark.json` (`--limit 10`, seed `42`, top-k `4`, judge `heuristic`)
- **Full artifacts:** `eval/results/metrics_table.md`, `eval/results/summary.json`, `eval/results/per_question.csv`, `eval/results/failure_analysis.md`

| Metric | Baseline | No Critic | Full Agentic | KP1 Target |
| --- | ---: | ---: | ---: | ---: |
| Precision@4 | 25.00% | 27.50% | 27.50% | — |
| Recall@4 | 80.00% | 90.00% | 90.00% | — |
| Recall@5 | 80.00% | 95.00% | 95.00% | — |
| Recall@8 | 80.00% | 95.00% | 95.00% | — |
| MRR | 0.850 | 0.825 | 0.783 | — |
| nDCG@5 | 0.792 | 0.822 | 0.792 | — |
| Version Routing Accuracy | 87.50% | 78.75% | 83.81% | > baseline |
| Citation Accuracy (Exact) | 75.00% | 95.00% | 30.00% | — |
| Citation Accuracy (Relaxed) | 77.50% | 95.00% | 30.00% | >= 80% |
| Citation Precision | 93.33% | 47.50% | 5.00% | — |
| Citation Recall | 75.00% | 95.00% | 25.00% | — |
| Stale Citation Rate | 17.50% | 5.00% | 0.00% | 0% |
| Faithfulness | 0.908 | 0.802 | 0.550 | >= 0.85 |
| Hallucination Rate | 0.092 | 0.198 | 0.450 | <= 0.15 |
| Answer Correctness | 0.616 | 0.616 | 0.372 | — |
| Mean Latency (s) | 11.012s | 37.391s | 80.977s | — |
| P95 Latency (s) | 16.600s | 67.038s | 121.357s | — |
| Avg LLM Calls / Query | 1.00 | 2.00 | 3.10 | — |
| Critic Retry Rate | 0.00% | 0.00% | 70.00% | — |

*(Note: `Version Conflict` and `Abstention F1` are `0.00` on `--limit 10` because Q01–Q10 contain only `direct`/`multi_evidence` questions; version-change and unanswerable questions are in Q11–Q30.)*
