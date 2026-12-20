"""
Fast Cloud-only LangSmith Experiment runner for ragavision-hybrid-v2 on RagaVision-Golden-15.
Runs RagaChatEngine(mode="hybrid") and evaluates with:
  1. Deterministic Retrieval Evaluator (hit_rate, mrr)
  2. Single-Call Groq Judge Evaluator (3-key rotation, 2 retries) returning:
     faithfulness, answer_relevancy, context_precision, context_recall, hallucination

Usage:
    .venv/bin/python evaluation/4_fast_langsmith_hybrid_v2.py
"""

import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv
from groq import Groq
from langsmith import Client

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "backend"))
load_dotenv(BASE_DIR / ".env", override=False)

from backend.raga_db import RAGA_DB_V3
from backend.rag_engine import RagaChatEngine

DATASET_NAME = "RagaVision-Golden-15"


def _collect_groq_keys() -> List[str]:
    keys: List[str] = []
    for env_name in ("GROQ_API_KEY", "GROQ_API_KEY_2", "GROQ_API_KEY_3", "GROQ_API_KEY_4"):
        val = os.getenv(env_name, "").strip()
        if val and val not in keys:
            keys.append(val)
    return keys


class RotatingGroqJudge:
    """Thread-safe single-call JSON judge rotating across 3 Groq keys and active models."""

    def __init__(self) -> None:
        self.keys = _collect_groq_keys()
        if not self.keys:
            raise RuntimeError("No GROQ_API_KEY found in .env")
        self.models = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
        self._idx = 0
        self._lock = threading.Lock()

    def _next_pair(self) -> Tuple[str, str]:
        with self._lock:
            total = len(self.keys) * len(self.models)
            pos = self._idx % total
            self._idx += 1
            m_idx = pos // len(self.keys)
            k_idx = pos % len(self.keys)
            return self.keys[k_idx], self.models[m_idx]

    def score(
        self,
        question: str,
        reference: str,
        contexts: List[str],
        answer: str,
    ) -> Dict[str, float]:
        ctx_block = "\n\n---\n\n".join(contexts)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a strict RAG evaluation judge. Score the RAG output on 5 metrics in [0.0, 1.0]:\n"
                    "1. faithfulness: Fraction of claims in ANSWER directly supported by CONTEXTS (1.0 = fully grounded).\n"
                    "2. answer_relevancy: How completely and directly ANSWER addresses QUESTION compared to REFERENCE.\n"
                    "3. context_precision: Fraction of retrieved CONTEXTS chunks that are actually relevant to QUESTION.\n"
                    "4. context_recall: Fraction of facts in REFERENCE that are present in CONTEXTS.\n"
                    "5. hallucination: Fraction of unsupported/fabricated claims in ANSWER (0.0 = no hallucination, 1.0 = hallucinated).\n"
                    "Respond ONLY with a valid JSON object containing those exact 5 float keys."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"QUESTION:\n{question}\n\n"
                    f"REFERENCE:\n{reference}\n\n"
                    f"CONTEXTS:\n{ctx_block}\n\n"
                    f"ANSWER:\n{answer}"
                ),
            },
        ]

        last_err: Optional[Exception] = None
        num_pairs = len(self.keys) * len(self.models)
        max_attempts = num_pairs * 4
        for attempt in range(max_attempts):
            api_key, model_name = self._next_pair()
            try:
                client = Groq(api_key=api_key)
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=512,
                )
                raw = (resp.choices[0].message.content or "").strip()
                fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw, re.IGNORECASE)
                if fence:
                    raw = fence.group(1).strip()
                s, e = raw.find("{"), raw.rfind("}")
                if s != -1 and e > s:
                    raw = raw[s : e + 1]
                data = json.loads(raw)
                out: Dict[str, float] = {}
                for k in ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "hallucination"):
                    v = float(data.get(k, 0.0))
                    out[k] = round(max(0.0, min(1.0, v)), 4)
                return out
            except Exception as exc:
                last_err = exc
                # Rotate immediately across keys/models before sleeping; cap retry backoff <= 1.0s
                if attempt >= num_pairs and attempt + 1 < max_attempts:
                    time.sleep(0.5)
                continue

        raise RuntimeError(f"All Groq judge attempts failed: {last_err}")


def _extract_target_terms(question: str, reference: str) -> Tuple[List[str], List[str]]:
    combined = f"{question} {reference}".lower()
    ragas_found = [
        raga for raga in RAGA_DB_V3.keys()
        if raga.lower() in combined or raga.lower().replace("_", " ") in combined
    ]
    ref_tokens = [
        tok for tok in re.findall(r"[a-zA-Z']+", reference.lower())
        if len(tok) >= 4 and tok not in {"raga", "this", "that", "with", "from", "which", "swara", "swaras"}
    ]
    return ragas_found, list(dict.fromkeys(ref_tokens))[:10]


def _compute_hit_mrr(
    retrieved_contexts: List[str],
    question: str,
    reference: str,
    ref_contexts: List[str],
) -> Tuple[float, float]:
    ragas_found, ref_tokens = _extract_target_terms(question, reference)
    for rank, chunk in enumerate(retrieved_contexts[:6]):
        c_low = (chunk or "").lower()
        if any((rc or "").strip().lower()[:80] in c_low for rc in ref_contexts if (rc or "").strip()):
            return 1.0, 1.0 / float(rank + 1)
        if any(r.lower() in c_low or r.lower().replace("_", " ") in c_low for r in ragas_found):
            return 1.0, 1.0 / float(rank + 1)
        if ref_tokens and sum(1 for t in ref_tokens if t in c_low) >= min(3, len(ref_tokens)):
            return 1.0, 1.0 / float(rank + 1)
    return 0.0, 0.0


def main() -> None:
    ls_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
    if not ls_key:
        raise RuntimeError("LANGSMITH_API_KEY / LANGCHAIN_API_KEY is not set.")

    engine = RagaChatEngine()
    engine.index_raga_knowledge()
    judge = RotatingGroqJudge()
    client = Client(api_key=ls_key)

    collected_rows: List[Dict[str, Any]] = []
    collected_latencies: List[Dict[str, float]] = []
    score_lock = threading.Lock()
    row_by_question: Dict[str, Dict[str, Any]] = {}

    def target(inputs: Dict[str, Any]) -> Dict[str, Any]:
        q = str(inputs.get("question", "")).strip()
        res = engine.query(q, filename=None, mode="hybrid", return_metrics=True)
        metrics = res.get("metrics", {})
        retrieve_ms = float(metrics.get("retrieval_ms", 0.0))
        rerank_ms = float(metrics.get("rerank_ms", 0.0))
        generate_ms = float(metrics.get("total_llm_ms", 0.0))
        total_ms = float(metrics.get("total_ms", 0.0))
        ttft_ms = float(metrics.get("ttft_ms", 0.0))
        lat_entry = {
            "retrieve_ms": retrieve_ms,
            "rerank_ms": rerank_ms,
            "generate_ms": generate_ms,
            "total_ms": total_ms,
            "ttft_ms": ttft_ms,
        }
        with score_lock:
            row = row_by_question.setdefault(q, {"question": q[:55]})
            row.update(lat_entry)
            collected_latencies.append(lat_entry)
        return {
            "answer": res.get("answer", ""),
            "retrieved_contexts": res.get("retrieved_contexts", []),
            "latency_s": round(total_ms / 1000.0, 4),
            "ttft_s": round(ttft_ms / 1000.0, 4),
            "retrieval_ms": round(retrieve_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
            "generate_ms": round(generate_ms, 2),
        }

    def retrieval_evaluator(run, example) -> Dict[str, Any]:
        q = str((example.inputs or {}).get("question", ""))
        ref = str((example.outputs or {}).get("reference", ""))
        ref_ctxs = (example.outputs or {}).get("reference_contexts") or []
        contexts = (run.outputs or {}).get("retrieved_contexts") or []
        hit, mrr = _compute_hit_mrr(contexts, q, ref, ref_ctxs)
        with score_lock:
            row = row_by_question.setdefault(q, {"question": q[:55]})
            row["hit_rate"] = hit
            row["mrr"] = round(mrr, 4)
        return {
            "results": [
                {"key": "hit_rate", "score": hit},
                {"key": "mrr", "score": round(mrr, 4)},
            ]
        }

    def groq_judge_evaluator(run, example) -> Dict[str, Any]:
        q = str((example.inputs or {}).get("question", ""))
        ref = str((example.outputs or {}).get("reference", ""))
        contexts = (run.outputs or {}).get("retrieved_contexts") or []
        answer = str((run.outputs or {}).get("answer", ""))
        t0 = time.perf_counter()
        scores = judge.score(q, ref, contexts, answer)
        judge_ms = (time.perf_counter() - t0) * 1000.0
        with score_lock:
            row = row_by_question.setdefault(q, {"question": q[:55]})
            row.update(scores)
            row["judge_ms"] = round(judge_ms, 2)
            collected_rows.append(row)
        return {
            "results": [{"key": k, "score": v} for k, v in scores.items()]
        }

    print(f"[Hybrid v6-fast] Running LangSmith evaluate() on '{DATASET_NAME}' (max_concurrency=2)...")
    exp_results = client.evaluate(
        target,
        data=DATASET_NAME,
        evaluators=[retrieval_evaluator, groq_judge_evaluator],
        experiment_prefix="ragavision-hybrid-v6-fast",
        description="Hybrid v6-fast: Immediate 429 key rotation (<=1s backoff), fetch_k=12, max_tokens=512, stage profiling",
        max_concurrency=2,
        blocking=True,
    )

    project = client.read_project(project_name=exp_results.experiment_name)
    exp_url = project.url or ""

    # Print per-row scores + timing breakdown
    all_rows = list(row_by_question.values())
    print("\n=== Per-Row Scores & Timing Breakdown (ragavision-hybrid-v6-fast) ===")
    for idx, r in enumerate(all_rows, start=1):
        print(
            f"  [{idx:02d}] hit={r.get('hit_rate', 0):.2f} mrr={r.get('mrr', 0):.2f} "
            f"prec={r.get('context_precision', 0):.2f} rec={r.get('context_recall', 0):.2f} "
            f"faith={r.get('faithfulness', 0):.2f} rel={r.get('answer_relevancy', 0):.2f} "
            f"hall={r.get('hallucination', 0):.2f} | "
            f"retrieve_ms={r.get('retrieve_ms', 0):.0f} rerank_ms={r.get('rerank_ms', 0):.0f} "
            f"generate_ms={r.get('generate_ms', 0):.0f} judge_ms={r.get('judge_ms', 0):.0f} "
            f"total_ms={r.get('total_ms', 0):.0f} | {r.get('question', '')}..."
        )

    # Aggregate scores
    agg: Dict[str, List[float]] = {}
    for entry in all_rows:
        for k in ("hit_rate", "mrr", "context_precision", "context_recall", "faithfulness", "answer_relevancy", "hallucination"):
            if k in entry:
                agg.setdefault(k, []).append(float(entry[k]))

    print("\n=== ragavision-hybrid-v6-fast Averages (15/15) ===")
    for k in ("hit_rate", "mrr", "context_precision", "context_recall", "faithfulness", "answer_relevancy", "hallucination"):
        vals = agg.get(k, [])
        avg = float(np.mean(vals)) if vals else 0.0
        print(f"  {k:<20}: {avg:.4f} ({len(vals)}/15 scored)")

    print("\n=== Stage Latency Percentiles (ms) ===")
    for stage in ("retrieve_ms", "rerank_ms", "generate_ms", "judge_ms", "total_ms", "ttft_ms"):
        arr = np.array([float(r.get(stage, 0.0)) for r in all_rows], dtype=float)
        print(
            f"  {stage:<14}: P50={float(np.percentile(arr, 50)):8.2f} ms | "
            f"P95={float(np.percentile(arr, 95)):8.2f} ms"
        )
    print(f"\nLangSmith Experiment  : {exp_results.experiment_name}")
    print(f"LangSmith URL         : {exp_url}")


if __name__ == "__main__":
    main()
