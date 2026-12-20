# RagaVision

RagaVision is a Hindustani classical music analysis and question-answering project built around two connected pipelines:

1. **Audio-to-Output Pipeline:** Takes a raw vocal or instrumental clip and identifies the raga, its traditional time of day (*Prahar*), its mood and wellness profile (Calm, Energy, Focus), and writes a structured PDF report.
2. **Hybrid RAG Pipeline:** Acts like an open-book exam over both our 40-raga theory database (`RAGA_DB_V3`) and the generated PDF neural report, answering questions strictly from retrieved evidence.

**Tech Stack:** Python, PyTorch, `librosa`, FastAPI, React, ChromaDB, `BM25Okapi`, `BAAI/bge-reranker-base`, Groq, and LangSmith.

---

## 1. Pipeline 1: Audio-to-Output (6 Simple Steps)

In Indian classical music, notes only make sense relative to the singer's or player's base tonic (*Sa*). Because every performer tunes to a different pitch, the audio side locks *Sa* first before checking any raga rules.

```text
Audio Clip -> Clean & Load -> Lock Sa (pYIN) -> Slice & Skip Silence -> Musical Clues -> 3-Judge Vote -> Mood + PDF Report
```

| Step | What Happens | Tools Used |
|---|---|---|
| **1. Clean & load** | Trims dead air if needed and loads the waveform. | `Audacity`, `librosa.load()` |
| **2. Find & lock base *Sa*** | Finds the singer's tonic and locks it as `locked_tonic` for the full clip. | `librosa.pyin()` |
| **3. Slice & skip silence** | Cuts audio into sliding windows and drops quiet gaps and breaths. | Sliding window, `yin`, `RMS` |
| **4. Extract musical clues** | Maps pitches to Swaras, finds Pakad phrases, Gamaka bends, Vadi/Samvadi, and timbre. | Swaras, Pakad, Gamaka, Vadi/Samvadi, `MFCCs` |
| **5. 3 Judges vote** | Combines symbolic raga rules (`RAGA_DB_V3`), `DTW` contour matching, and `CLAP` cosine similarity to pick the raga and its **Prahar** (e.g., Night vs. Morning). | `RAGA_DB_V3`, `DTW`, `CLAP` (PyTorch) |
| **6. Mood & PDF report** | Blends traditional *Rasa* from `RAGA_DB_V3` with `CLAP` mood scores into Calm, Energy, and Focus scores, saves feedback locally, and writes `report_Yaman_vocal_02.pdf`. | `FPDF`, local feedback DB |

---

## 2. Pipeline 2: Hybrid RAG (Open-Book Exam — 3 Traced Steps)

Once the PDF report is saved, the RAG pipeline indexes it into ChromaDB alongside `RAGA_DB_V3`. Every user question flows through three traced LangSmith spans:

1. **`raga_rag_query`:** Cleans up typos and truncated words, expands Hindustani music synonyms, and routes the query.
2. **`raga_rag_retrieve` (~0.08s):** Runs dense vector search (`ChromaDB` + `all-MiniLM-L6-v2`) and keyword search (`BM25Okapi`), merges them with Reciprocal Rank Fusion (RRF), reranks with `BAAI/bge-reranker-base`, and applies named-raga guarantees plus Time/Rasa metadata filters.
3. **`raga_rag_generate`:** Sends only the retrieved pages to the Groq LLM, with strict rules to connect both `RAGA_DB_V3` and the PDF report without inventing outside facts.

---

## 3. Simple Metrics Guide

- **Hit Rate@K:** Did at least one right chunk show up in the top K results compared to the golden ground truth?
- **MRR (Mean Reciprocal Rank):** How close to rank #1 did the first right chunk land?
- **Context Precision / Recall:** Precision checks whether we avoided packing extra junk chunks; Recall checks whether we actually fetched all the needed facts.
- **Faithfulness / Hallucination / Relevancy:** Faithfulness checks if the answer sticks to the retrieved text, Hallucination checks if anything was made up (`0.00` is best), and Relevancy checks if the answer actually answered what was asked.

---

## 4. Evaluation Proof Screenshots

All screenshots below come from our 15-question LangSmith benchmark (`RagaVision-Golden-15`).

### Baseline (`ragavision-hybrid-v2` early run)
This early run shows where the pipeline started before our chunking, entity-routing, and prompt fixes (compared against our earlier Semantic-Only baseline).

![Baseline evaluation metrics](Proofs/01_baseline_eval/v1_baseline.png)

### Stage 1 — `raga_rag_query` (Semantic-Only vs. Hybrid)

| Semantic-Only | Hybrid |
|---|---|
| ![Query trace semantic](Proofs/02_query_normalization_traces/semantic.png) | ![Query trace hybrid](Proofs/02_query_normalization_traces/hybrid.png) |

### Stage 2 — `raga_rag_retrieve` (Semantic-Only vs. Hybrid)
Notice that Hybrid retrieval itself takes about **0.08s** in the trace—vector + BM25 + reranking is not the slow part of the pipeline.

| Semantic-Only | Hybrid |
|---|---|
| ![Retrieve trace semantic](Proofs/03_context_retrieval_traces/semantic.png) | ![Retrieve trace hybrid](Proofs/03_context_retrieval_traces/hybrid.png) |

### Stage 3 — `raga_rag_generate` (Semantic-Only vs. Hybrid)

| Semantic-Only | Hybrid |
|---|---|
| ![Generate trace semantic](Proofs/04_answer_generation_traces/semantic.png) | ![Generate trace hybrid](Proofs/04_answer_generation_traces/hybrid.png) |

---

## 5. The 6 Fixes That Lifted the Scores

1. **Hybrid Search + RRF + BGE Reranker:** Paired ChromaDB dense vectors with `BM25Okapi` and `BAAI/bge-reranker-base` so exact swara names and rare terms stopped getting buried.
2. **Section-Aware PDF Chunking:** Raised chunk size to `1500` characters with an explicit `[Raga Vision Neural Analysis Report]` header so the Neural Feature Extraction Grid and Therapy tables stayed intact in one chunk.
3. **Query Typo Cleanup & Synonym Expansion:** Fixed noisy words (`whitch`, `aftern`, `perfromed`) and mapped terms like `monsoon` -> `Rainy Season` and `compassion` -> `Karuna`.
4. **Named-Raga Guarantee & Time/Rasa Filtering:** Stopped padding single-raga lookups to 6 chunks (which had dragged Context Precision down to `0.17–0.33`) and filtered category questions directly by `Time` and `Rasa`.
5. **Strict Grounded, Cross-Document Prompting:** Forced the LLM to separate the PDF filename (`report_Yaman_vocal_02.pdf`) from actual theory matches—linking `most_frequent: Dha` in the report to `Raga Marwa` (`Vadi=Dha`) instead of guessing `Yaman`.
6. **Single-Call Groq Judge with 3-Key 429 Rotation:** Replaced flaky multi-call judge runs so all `15/15` rows received scores with zero `"No feedback"` drops.

---

## 6. Final Scores (`ragavision-hybrid-v6`) & Honest Limits

| Metric | Semantic Baseline | Hybrid `v6` (Final) |
|---|---:|---:|
| **Hit Rate** | 0.733 | **1.00** |
| **MRR** | 0.51 | **0.89** |
| **Context Precision** | 0.33 | **0.96** |
| **Context Recall** | 0.49 | **0.93** |
| **Faithfulness** | 0.56 | **1.00** |
| **Answer Relevancy** | 0.65 | **0.93** |
| **Hallucination** | — | **0.00** |
| **Logged Cost** | $0.00 | **$0.00** |

![Final v6 scores](Proofs/05_final_hybrid_v6_eval/v6_scores.png)

![Final v6 latency and cost](Proofs/05_final_hybrid_v6_eval/v6_latency_and_cost.png)

*(Note: The narrow latency screenshot above shows `~5.00s` P50 from our `v6-fast` run, whereas `v6` itself measured `16.28s` P50 total latency due to generation length and 429 retry backoffs.)*

**Honest Limits:**
- `RagaVision-Golden-15` is a 15-question test set, which is good for fast iteration but small for broad statistical claims.
- Earlier runs had real bumps: `v2` lost recall when we capped chunks at 1–3, and `v4` had a `"No feedback"` drop until we added 4x retries in `v5`.
- `v6` prioritizes accuracy over speed (`16.28s` P50), whereas `v6-fast` cuts P50 to `~5.05s` with a slight trade-off on generation stability.

---

## 7. Author

**Prajwal Ishwar Naik** — B.Tech CSE, Presidency University, Bengaluru  
Email: `naikprajwal489@gmail.com` | GitHub: [github.com/Prajwal-ishwar-naik](https://github.com/Prajwal-ishwar-naik) | LinkedIn: [linkedin.com/in/prajwal-naik-616691306](https://linkedin.com/in/prajwal-naik-616691306)
