# Compliance RAG Evaluation Metrics

- **Dataset:** `compliance_rag/critic_agent/benchmark.json` (10 questions)
- **Seed:** `42` | **Top-k:** `4` | **Judge:** `heuristic` | **Embeddings:** `local_qwen3_embedding`

## 1. Internal Benchmark (3-Way Ablation)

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
| Version Conflict (P / R / F1) | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | R >= 70% |
| Abstention F1 | 0.000 | 0.000 | 0.000 | — |
| Mean Latency (s) | 11.012s | 37.391s | 80.977s | — |
| P95 Latency (s) | 16.600s | 67.038s | 121.357s | — |
| Avg LLM Calls / Query | 1.00 | 2.00 | 3.10 | — |
| Critic Retry Rate | 0.00% | 0.00% | 70.00% | — |

## 2. LegalBench-RAG-mini vs Published Baselines

| System / Subset | Precision@4 | Recall@4 | Recall@8 | Notes |
| --- | ---: | ---: | ---: | --- |
| Published Baseline — PrivacyQA | 6.41% | 20.88% | 32.38% | arxiv:2408.10343 |
| Published Baseline — ContractNLI | 12.53% | 29.79% | 45.59% | arxiv:2408.10343 |
| Published Baseline — CUAD | 5.98% | 27.92% | 40.70% | arxiv:2408.10343 |
| Published Baseline — Overall (ALL) | 4.97% | 21.30% | 34.51% | arxiv:2408.10343 |
| **Compliance RAG RetrieverAgent (PrivacyQA)** | **28.24%** | **100.00%** | **100.00%** | fixture |
