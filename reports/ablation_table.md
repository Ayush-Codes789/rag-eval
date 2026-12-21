| Configuration | Recall@5 | MRR | PaperHit@5 | Easy / Med / Hard Recall | Misses | RerankDrops | p95 Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 only | 0.583 | 0.667 | 1.000 | 0.80 / 0.50 / 0.45 | 4 | 0 | 12.3 |
| Dense only (Chroma) | 0.533 | 0.489 | 1.000 | 0.60 / 0.50 / 0.50 | 5 | 0 | 60.3 |
| Hybrid (BM25 + Dense + RRF) | 0.683 | 0.552 | 1.000 | 0.80 / 0.70 / 0.55 | 2 | 0 | 41.7 |
| Hybrid + Cross-Encoder | 0.811 | 0.786 | 1.000 | 1.00 / 0.77 / 0.67 | 0 | 0 | 730.3 |
