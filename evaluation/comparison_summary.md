# Raga Vision RAG Evaluation (Ragas): Semantic Baseline vs. Hybrid + Reranking

Evaluated on **15** Ragas-synthesized queries from `evaluation/golden_raga_eval.json`.

## Before vs. After Comparison

| Metric | Semantic Baseline | Hybrid (Dense + BM25 + RRF + BGE) | Delta |
|---|---:|---:|---:|
| **Hit Rate@6** | 0.7333 | 1.0000 | +36.4% |
| **MRR** | 0.5111 | 0.8611 | +68.5% |
| **Context Precision (Ragas)** | 0.3333 | 0.4500 | +35.0% |
| **Context Recall (Ragas)** | 0.4935 | 0.6909 | +40.0% |
| **Faithfulness (Ragas)** | 0.5625 | 0.9445 | +67.9% |
| **Answer Relevancy (Ragas)** | 0.6450 | 0.8043 | +24.7% |
| **P50 Total Latency (s)** | 6.6700 | 9.1120 | +36.6% |
| **P95 Total Latency (s)** | 13.1396 | 12.1111 | -7.8% |
| **P50 TTFT (s)** | 6.5610 | 8.1537 | +24.3% |
| **P95 TTFT (s)** | 12.7575 | 11.5901 | -9.2% |
| **Avg Retrieval Latency (ms)** | 93.31 | 817.63 | +776.3% |

## Resume Bullet Points (Measured Ragas Numbers)

- Engineered a **Hybrid RAG pipeline** (ChromaDB dense search + `BM25Okapi` + Reciprocal Rank Fusion + `BAAI/bge-reranker-base` Cross-Encoder), improving **Hit Rate@6** from **73.33%** to **100.00%** and **MRR** from **0.511** to **0.861** across 15 Ragas-synthesized queries.
- Benchmarked RAG quality with **Ragas `evaluate()`** and LangSmith tracing, moving **Context Precision** from **0.333** to **0.450**, **Context Recall** from **0.493** to **0.691**, **Faithfulness** from **0.562** to **0.945**, and **Answer Relevancy** from **0.645** to **0.804**.
- Instrumented streaming token telemetry achieving **8.15s P50 TTFT** (**11.59s P95 TTFT**) and **9.11s P50 total latency** with **817.6 ms** average hybrid retrieval latency.
