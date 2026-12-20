# Compliance RAG Evaluation Metrics

- **Dataset:** `compliance_rag/critic_agent/benchmark.json` (30 questions)
- **Seed:** `42` | **Top-k:** `4` | **Judge:** `llm` | **Embeddings:** `local_qwen3_embedding`

## 1. Internal Benchmark (3-Way Ablation)

| Metric | Baseline | No Critic | Full Agentic | KP1 Target |
| --- | ---: | ---: | ---: | ---: |
| Precision@4 | 33.70% | 33.70% | 33.70% | — |
| Recall@4 | 89.13% | 89.13% | 89.13% | — |
| Recall@5 | 89.13% | 89.13% | 89.13% | — |
| Recall@8 | 89.13% | 89.13% | 89.13% | — |
| MRR | 0.898 | 0.898 | 0.898 | — |
| nDCG@5 | 0.842 | 0.842 | 0.842 | — |
| Version Routing Accuracy | 89.29% | 89.29% | 89.29% | > baseline |
| Citation Accuracy (Exact) | 70.29% | 84.78% | 85.51% | — |
| Citation Accuracy (Relaxed) | 78.99% | 91.30% | 91.30% | >= 80% |
| Citation Precision | 56.38% | 77.11% | 84.84% | — |
| Citation Recall | 86.96% | 86.96% | 86.96% | — |
| Stale Citation Rate | 5.36% | 7.14% | 5.95% | 0% |
| Faithfulness | 0.646 | 0.768 | 0.831 | >= 0.85 |
| Hallucination Rate | 0.354 | 0.232 | 0.169 | <= 0.15 |
| Answer Correctness | 0.627 | 0.644 | 0.633 | — |
| Version Conflict (P / R / F1) | 0.71 / 0.83 / 0.77 | 0.71 / 0.83 / 0.77 | 0.75 / 1.00 / 0.86 | R >= 70% |
| Abstention F1 | 0.625 | 0.600 | 0.667 | — |
| Mean Latency (s) | 8.085s | 16.508s | 26.118s | — |
| P95 Latency (s) | 9.858s | 19.204s | 29.195s | — |
| Avg LLM Calls / Query | 1.00 | 1.93 | 2.93 | — |
| Critic Retry Rate | 0.00% | 0.00% | 0.00% | — |

## 2. LegalBench-RAG-mini vs Published Baselines

| System / Subset | Precision@4 | Recall@4 | Recall@8 | Notes |
| --- | ---: | ---: | ---: | --- |
| Published Baseline — PrivacyQA | 6.41% | 20.88% | 32.38% | arxiv:2408.10343 |
| Published Baseline — ContractNLI | 12.53% | 29.79% | 45.59% | arxiv:2408.10343 |
| Published Baseline — CUAD | 5.98% | 27.92% | 40.70% | arxiv:2408.10343 |
| Published Baseline — Overall (ALL) | 4.97% | 21.30% | 34.51% | arxiv:2408.10343 |
| **Compliance RAG RetrieverAgent (PrivacyQA)** | **28.24%** | **100.00%** | **100.00%** | fixture |
