"""
A/B Benchmark using Ragas evaluate(): Dense Semantic Baseline vs. Hybrid + BGE Reranking

Evaluates both modes with Ragas metrics:
- LLMContextPrecisionWithReference (Context Precision)
- LLMContextRecall (Context Recall)
- Faithfulness
- ResponseRelevancy (Answer Relevancy)

Plus deterministic retrieval & wall-clock latency metrics:
- Hit Rate@6 & MRR
- P50 / P95 Total Latency (s)
- P50 / P95 TTFT (s)
- Avg Retrieval Latency (ms)

Usage:
    python evaluation/2_compare_semantic_vs_hybrid.py --limit 3
    python evaluation/2_compare_semantic_vs_hybrid.py
"""

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import nest_asyncio
# Prevent ragas from monkey-patching Python 3.14 asyncio (fixes RuntimeError: Timeout should be used inside a task)
nest_asyncio.apply = lambda *a, **k: None
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "backend"))
sys.path.insert(0, str(BASE_DIR / "evaluation"))
load_dotenv(BASE_DIR / ".env", override=False)
_ls_project = os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT") or "default"
if os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true" or os.getenv("LANGSMITH_TRACING", "").lower() == "true":
    print(f"[LangSmith] Tracing enabled -> project: {_ls_project} (https://smith.langchain.com)")

from ragas_llm import get_ragas_provider_builders

from backend.raga_db import RAGA_DB_V3
from backend.rag_engine import RagaChatEngine


def _extract_target_terms(item: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """
    Extract expected raga names and reference keywords/phrases from a Ragas
    TestsetGenerator item (user_input, reference, reference_contexts).
    """
    question = str(item.get("user_input") or item.get("question") or "")
    reference = str(item.get("reference") or item.get("ground_truth") or "")
    ref_contexts = item.get("reference_contexts") or []
    if isinstance(ref_contexts, str):
        ref_contexts = [ref_contexts]

    combined = f"{question} {reference}".lower()
    ragas_found = []
    for raga in RAGA_DB_V3.keys():
        if raga.lower() in combined or raga.lower().replace("_", " ") in combined:
            ragas_found.append(raga)

    # Extract meaningful reference tokens (>= 4 chars) if no raga name is explicitly in question
    ref_tokens = [
        tok for tok in re.findall(r"[a-zA-Z']+", reference.lower())
        if len(tok) >= 4 and tok not in {"raga", "this", "that", "with", "from", "which", "swara", "swaras"}
    ]
    return ragas_found, list(dict.fromkeys(ref_tokens))[:10]


def _is_chunk_relevant(
    chunk: str,
    ragas_found: List[str],
    ref_tokens: List[str],
    ref_contexts: List[str],
) -> bool:
    c_low = (chunk or "").lower()

    # 1. Exact overlap with Ragas reference_contexts
    for rc in ref_contexts:
        rc_clean = (rc or "").strip().lower()
        if rc_clean and (rc_clean[:80] in c_low or c_low[:80] in rc_clean):
            return True

    # 2. Expected Raga name match
    for raga in ragas_found:
        if raga.lower() in c_low or raga.lower().replace("_", " ") in c_low:
            return True

    # 3. Reference token overlap
    if ref_tokens:
        hits = sum(1 for tok in ref_tokens if tok in c_low)
        if hits >= min(3, len(ref_tokens)):
            return True

    return False


def compute_hit_and_mrr(
    retrieved_contexts: List[str],
    item: Dict[str, Any],
    k: int = 6,
) -> Tuple[float, float]:
    ragas_found, ref_tokens = _extract_target_terms(item)
    ref_contexts = item.get("reference_contexts") or []
    if isinstance(ref_contexts, str):
        ref_contexts = [ref_contexts]

    for rank, chunk in enumerate(retrieved_contexts[:k]):
        if _is_chunk_relevant(chunk, ragas_found, ref_tokens, ref_contexts):
            return 1.0, 1.0 / float(rank + 1)
    return 0.0, 0.0


def _build_groq_ragas_llm() -> LangchainLLMWrapper:
    return build_groq_ragas_llm(temperature=0.0)


def _build_openrouter_ragas_llm() -> LangchainLLMWrapper:
    return build_openrouter_ragas_llm(temperature=0.0)


def _safe_mean(values: List[Any]) -> float:
    nums = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return round(float(np.mean(nums)), 4) if nums else 0.0


def run_ragas_evaluation(
    samples: List[SingleTurnSample],
    ragas_embeddings: LangchainEmbeddingsWrapper,
    provider: str = "auto",
) -> Dict[str, Any]:
    eval_dataset = EvaluationDataset(samples=samples)
    run_config = RunConfig(timeout=180, max_workers=1, max_retries=5)
    metrics = [
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
        Faithfulness(),
        ResponseRelevancy(),
    ]

    last_err: Optional[Exception] = None
    for provider_name, builder in get_ragas_provider_builders(temperature=0.0, provider=provider):
        try:
            print(f"[RAGAS] Evaluating {len(samples)} samples with {provider_name}...")
            ragas_llm = builder()
            result = evaluate(
                dataset=eval_dataset,
                metrics=metrics,
                llm=ragas_llm,
                embeddings=ragas_embeddings,
                run_config=run_config,
            )
            df = result.to_pandas()
            # Ensure we didn't get all-NaN due to provider errors
            score_cols = [
                c for c in df.columns
                if c not in {"user_input", "retrieved_contexts", "response", "reference"}
            ]
            if score_cols and df[score_cols].dropna(how="all").empty:
                raise RuntimeError(f"{provider_name} produced all-NaN Ragas scores.")
            return {"df": df, "provider": provider_name}
        except Exception as exc:
            last_err = exc
            print(f"[RAGAS] {provider_name} failed ({exc}); trying fallback...")

    raise RuntimeError(f"Ragas evaluate() failed on all providers: {last_err}")


def run_mode(
    engine: RagaChatEngine,
    dataset: List[Dict[str, Any]],
    mode: str,
    ragas_embeddings: LangchainEmbeddingsWrapper,
    provider: str = "auto",
) -> Dict[str, Any]:
    print(f"\n=== Running Mode: {mode.upper()} ({len(dataset)} queries) ===")
    samples: List[SingleTurnSample] = []
    records: List[Dict[str, Any]] = []

    for idx, item in enumerate(dataset, start=1):
        question = str(item.get("user_input") or item.get("question") or "")
        reference = str(item.get("reference") or item.get("ground_truth") or "")
        synthesizer = str(item.get("synthesizer_name") or item.get("query_type") or "ragas")

        print(f"[{mode}] ({idx}/{len(dataset)}) [{synthesizer}]: {question[:75]}...")
        res = engine.query(question, filename=None, mode=mode, return_metrics=True)
        contexts = res.get("retrieved_contexts", [])
        answer = res.get("answer", "")
        metrics = res.get("metrics", {})

        hit, mrr = compute_hit_and_mrr(contexts, item, k=6)

        samples.append(
            SingleTurnSample(
                user_input=question,
                retrieved_contexts=contexts,
                response=answer,
                reference=reference,
            )
        )
        records.append(
            {
                "index": idx,
                "synthesizer_name": synthesizer,
                "user_input": question,
                "reference": reference,
                "response": answer,
                "retrieved_contexts": contexts,
                "retrieval": {"hit_at_6": hit, "mrr": mrr},
                "metrics": metrics,
            }
        )

    ragas_out = run_ragas_evaluation(samples, ragas_embeddings, provider=provider)
    df = ragas_out["df"]

    # Attach per-row Ragas scores
    col_map = {
        "context_precision": next((c for c in df.columns if "context_precision" in c.lower()), None),
        "context_recall": next((c for c in df.columns if "context_recall" in c.lower()), None),
        "faithfulness": next((c for c in df.columns if "faithfulness" in c.lower()), None),
        "answer_relevancy": next((c for c in df.columns if "relevancy" in c.lower()), None),
    }

    for i, rec in enumerate(records):
        row = df.iloc[i]
        rec["ragas"] = {
            k: (round(float(row[col]), 4) if col and row[col] is not None and not np.isnan(row[col]) else None)
            for k, col in col_map.items()
        }

    total_lat_s = np.array([r["metrics"]["total_ms"] / 1000.0 for r in records], dtype=float)
    ttft_s = np.array([r["metrics"]["ttft_ms"] / 1000.0 for r in records], dtype=float)
    ret_ms = np.array([r["metrics"]["retrieval_ms"] for r in records], dtype=float)

    summary = {
        "count": len(records),
        "judge_provider": ragas_out["provider"],
        "hit_rate_at_6": round(float(np.mean([r["retrieval"]["hit_at_6"] for r in records])), 4),
        "mrr": round(float(np.mean([r["retrieval"]["mrr"] for r in records])), 4),
        "context_precision": _safe_mean([r["ragas"]["context_precision"] for r in records]),
        "context_recall": _safe_mean([r["ragas"]["context_recall"] for r in records]),
        "faithfulness": _safe_mean([r["ragas"]["faithfulness"] for r in records]),
        "answer_relevancy": _safe_mean([r["ragas"]["answer_relevancy"] for r in records]),
        "p50_total_latency_s": round(float(np.percentile(total_lat_s, 50)), 4),
        "p95_total_latency_s": round(float(np.percentile(total_lat_s, 95)), 4),
        "p50_ttft_s": round(float(np.percentile(ttft_s, 50)), 4),
        "p95_ttft_s": round(float(np.percentile(ttft_s, 95)), 4),
        "avg_retrieval_ms": round(float(np.mean(ret_ms)), 2),
    }

    return {"mode": mode, "summary": summary, "results": records}


def _pct_delta(before: float, after: float) -> str:
    if before == 0:
        return "N/A"
    diff = ((after - before) / abs(before)) * 100.0
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.1f}%"


def build_comparison_markdown(sem: Dict[str, Any], hyb: Dict[str, Any]) -> str:
    s = sem["summary"]
    h = hyb["summary"]

    lines = [
        "# Raga Vision RAG Evaluation (Ragas): Semantic Baseline vs. Hybrid + Reranking",
        "",
        f"Evaluated on **{s['count']}** Ragas-synthesized queries from `evaluation/golden_raga_eval.json`.",
        "",
        "## Before vs. After Comparison",
        "",
        "| Metric | Semantic Baseline | Hybrid (Dense + BM25 + RRF + BGE) | Delta |",
        "|---|---:|---:|---:|",
        f"| **Hit Rate@6** | {s['hit_rate_at_6']:.4f} | {h['hit_rate_at_6']:.4f} | {_pct_delta(s['hit_rate_at_6'], h['hit_rate_at_6'])} |",
        f"| **MRR** | {s['mrr']:.4f} | {h['mrr']:.4f} | {_pct_delta(s['mrr'], h['mrr'])} |",
        f"| **Context Precision (Ragas)** | {s['context_precision']:.4f} | {h['context_precision']:.4f} | {_pct_delta(s['context_precision'], h['context_precision'])} |",
        f"| **Context Recall (Ragas)** | {s['context_recall']:.4f} | {h['context_recall']:.4f} | {_pct_delta(s['context_recall'], h['context_recall'])} |",
        f"| **Faithfulness (Ragas)** | {s['faithfulness']:.4f} | {h['faithfulness']:.4f} | {_pct_delta(s['faithfulness'], h['faithfulness'])} |",
        f"| **Answer Relevancy (Ragas)** | {s['answer_relevancy']:.4f} | {h['answer_relevancy']:.4f} | {_pct_delta(s['answer_relevancy'], h['answer_relevancy'])} |",
        f"| **P50 Total Latency (s)** | {s['p50_total_latency_s']:.4f} | {h['p50_total_latency_s']:.4f} | {_pct_delta(s['p50_total_latency_s'], h['p50_total_latency_s'])} |",
        f"| **P95 Total Latency (s)** | {s['p95_total_latency_s']:.4f} | {h['p95_total_latency_s']:.4f} | {_pct_delta(s['p95_total_latency_s'], h['p95_total_latency_s'])} |",
        f"| **P50 TTFT (s)** | {s['p50_ttft_s']:.4f} | {h['p50_ttft_s']:.4f} | {_pct_delta(s['p50_ttft_s'], h['p50_ttft_s'])} |",
        f"| **P95 TTFT (s)** | {s['p95_ttft_s']:.4f} | {h['p95_ttft_s']:.4f} | {_pct_delta(s['p95_ttft_s'], h['p95_ttft_s'])} |",
        f"| **Avg Retrieval Latency (ms)** | {s['avg_retrieval_ms']:.2f} | {h['avg_retrieval_ms']:.2f} | {_pct_delta(s['avg_retrieval_ms'], h['avg_retrieval_ms'])} |",
        "",
        "## Resume Bullet Points (Measured Ragas Numbers)",
        "",
        (
            f"- Engineered a **Hybrid RAG pipeline** (ChromaDB dense search + `BM25Okapi` + Reciprocal Rank Fusion + "
            f"`BAAI/bge-reranker-base` Cross-Encoder), improving **Hit Rate@6** from **{s['hit_rate_at_6']:.2%}** to "
            f"**{h['hit_rate_at_6']:.2%}** and **MRR** from **{s['mrr']:.3f}** to **{h['mrr']:.3f}** across "
            f"{s['count']} Ragas-synthesized queries."
        ),
        (
            f"- Benchmarked RAG quality with **Ragas `evaluate()`** and LangSmith tracing, moving **Context Precision** "
            f"from **{s['context_precision']:.3f}** to **{h['context_precision']:.3f}**, **Context Recall** from "
            f"**{s['context_recall']:.3f}** to **{h['context_recall']:.3f}**, **Faithfulness** from "
            f"**{s['faithfulness']:.3f}** to **{h['faithfulness']:.3f}**, and **Answer Relevancy** from "
            f"**{s['answer_relevancy']:.3f}** to **{h['answer_relevancy']:.3f}**."
        ),
        (
            f"- Instrumented streaming token telemetry achieving **{h['p50_ttft_s']:.2f}s P50 TTFT** "
            f"(**{h['p95_ttft_s']:.2f}s P95 TTFT**) and **{h['p50_total_latency_s']:.2f}s P50 total latency** "
            f"with **{h['avg_retrieval_ms']:.1f} ms** average hybrid retrieval latency."
        ),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Semantic vs Hybrid RAG using Ragas evaluate()")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of queries for a fast dry-run")
    parser.add_argument(
        "--provider",
        choices=["auto", "groq", "openrouter"],
        default="auto",
        help="Cloud Ragas judge LLM provider (default: auto = Groq with OpenRouter fallback)",
    )
    args = parser.parse_args()

    golden_path = BASE_DIR / "evaluation" / "golden_raga_eval.json"
    if not golden_path.exists():
        raise FileNotFoundError(
            f"{golden_path} not found. Run `python evaluation/1_make_golden_dataset.py` first."
        )

    with open(golden_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    if args.limit is not None and args.limit > 0:
        dataset = dataset[: args.limit]

    engine = RagaChatEngine()
    engine.index_raga_knowledge()

    ragas_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    )

    eval_dir = BASE_DIR / "evaluation"
    sem_path = eval_dir / "results_semantic.json"
    hyb_path = eval_dir / "results_hybrid.json"
    md_path = eval_dir / "comparison_summary.md"

    semantic_out = run_mode(engine, dataset, mode="semantic", ragas_embeddings=ragas_embeddings, provider=args.provider)
    with open(sem_path, "w", encoding="utf-8") as f:
        json.dump(semantic_out, f, indent=2, ensure_ascii=False, default=str)

    hybrid_out = run_mode(engine, dataset, mode="hybrid", ragas_embeddings=ragas_embeddings, provider=args.provider)
    with open(hyb_path, "w", encoding="utf-8") as f:
        json.dump(hybrid_out, f, indent=2, ensure_ascii=False, default=str)

    summary_md = build_comparison_markdown(semantic_out, hybrid_out)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(summary_md)

    print(f"\nSaved:\n- {sem_path}\n- {hyb_path}\n- {md_path}")


if __name__ == "__main__":
    main()
