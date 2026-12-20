# LegalBench-RAG-mini (PrivacyQA) Comparison

- **Documents:** 2 | **Chunks:** 5 | **Queries:** 3
- **Embeddings:** `hash_fallback` | **Fixture mode:** `True`

| System / Subset | Precision@4 | Recall@4 | Recall@8 | MRR | nDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Published Baseline — PrivacyQA | 6.41% | 20.88% | 32.38% | — | — |
| Published Baseline — ContractNLI | 12.53% | 29.79% | 45.59% | — | — |
| Published Baseline — CUAD | 5.98% | 27.92% | 40.70% | — | — |
| Published Baseline — Overall (ALL) | 4.97% | 21.30% | 34.51% | — | — |
| **Compliance RAG RetrieverAgent (PrivacyQA)** | **28.24%** | **100.00%** | **100.00%** | 1.000 | 1.000 |
