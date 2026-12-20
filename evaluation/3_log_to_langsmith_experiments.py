"""
Push the 15-question golden dataset and pre-computed Semantic vs. Hybrid Ragas
benchmark results into LangSmith Datasets & Experiments with ZERO LLM calls.

Usage:
    .venv/bin/python evaluation/3_log_to_langsmith_experiments.py
"""

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langsmith import Client

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)

DATASET_NAME = "RagaVision-Golden-15"
EVAL_DIR = BASE_DIR / "evaluation"


def _load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _valid_score(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, 4)
    except Exception:
        return None


def get_or_create_dataset(client: Client, golden_items: List[Dict[str, Any]]):
    if client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.read_dataset(dataset_name=DATASET_NAME)
        existing_examples = list(client.list_examples(dataset_id=dataset.id))
        existing_questions = {
            (ex.inputs or {}).get("question", "").strip() for ex in existing_examples
        }
        print(
            f"[LangSmith] Reusing existing dataset '{DATASET_NAME}' "
            f"({len(existing_examples)} existing examples)."
        )
    else:
        dataset = client.create_dataset(
            dataset_name=DATASET_NAME,
            description=(
                "15-question Hindustani Classical Music (Raga) RAG evaluation dataset "
                "synthesized via Ragas TestsetGenerator."
            ),
        )
        existing_questions = set()
        print(f"[LangSmith] Created dataset '{DATASET_NAME}'.")

    to_create = []
    for item in golden_items:
        q = str(item.get("user_input", "")).strip()
        if not q or q in existing_questions:
            continue
        to_create.append(
            {
                "inputs": {"question": q},
                "outputs": {
                    "reference": item.get("reference", ""),
                    "reference_contexts": item.get("reference_contexts", []),
                    "synthesizer_name": item.get("synthesizer_name", ""),
                },
            }
        )

    if to_create:
        client.create_examples(
            inputs=[e["inputs"] for e in to_create],
            outputs=[e["outputs"] for e in to_create],
            dataset_id=dataset.id,
        )
        print(f"[LangSmith] Added {len(to_create)} examples to '{DATASET_NAME}'.")

    return dataset


def run_saved_experiment(
    client: Client,
    dataset_name: str,
    results_json_path: Path,
    experiment_prefix: str,
    description: str,
) -> Dict[str, str]:
    payload = _load_json(results_json_path)
    records = payload.get("results", [])
    by_question: Dict[str, Dict[str, Any]] = {
        str(r.get("user_input", "")).strip(): r for r in records
    }

    def target(inputs: Dict[str, Any]) -> Dict[str, Any]:
        q = str(inputs.get("question", "")).strip()
        rec = by_question.get(q)
        if rec is None:
            return {"answer": "", "retrieved_contexts": [], "latency_s": 0.0}
        total_ms = float(rec.get("metrics", {}).get("total_ms", 0.0) or 0.0)
        return {
            "answer": rec.get("response", ""),
            "retrieved_contexts": rec.get("retrieved_contexts", []),
            "latency_s": round(total_ms / 1000.0, 4),
        }

    def eval_precomputed_metrics(run, example) -> Dict[str, Any]:
        q = str((example.inputs or {}).get("question", "")).strip()
        rec = by_question.get(q)
        if rec is None:
            return {"results": []}

        retrieval = rec.get("retrieval", {})
        ragas = rec.get("ragas", {})
        raw_metrics = {
            "hit_rate": retrieval.get("hit_at_6"),
            "mrr": retrieval.get("mrr"),
            "context_precision": ragas.get("context_precision"),
            "context_recall": ragas.get("context_recall"),
            "faithfulness": ragas.get("faithfulness"),
            "answer_relevancy": ragas.get("answer_relevancy"),
        }

        results_list = []
        for metric_key, raw_val in raw_metrics.items():
            score = _valid_score(raw_val)
            if score is not None:
                results_list.append({"key": metric_key, "score": score})

        return {"results": results_list}

    print(f"[LangSmith] Logging experiment '{experiment_prefix}' from {results_json_path.name}...")
    exp_results = client.evaluate(
        target,
        data=dataset_name,
        evaluators=[eval_precomputed_metrics],
        experiment_prefix=experiment_prefix,
        description=description,
        metadata={
            "mode": payload.get("mode"),
            "summary": payload.get("summary", {}),
            "source_file": results_json_path.name,
        },
        max_concurrency=1,
        blocking=True,
    )

    exp_name = exp_results.experiment_name
    project = client.read_project(project_name=exp_name)
    return {"experiment_name": exp_name, "url": project.url or ""}


def main() -> None:
    api_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
    if not api_key:
        raise RuntimeError("LANGSMITH_API_KEY / LANGCHAIN_API_KEY is not set in .env.")

    golden_items = _load_json(EVAL_DIR / "golden_raga_eval.json")
    client = Client(api_key=api_key)

    dataset = get_or_create_dataset(client, golden_items)

    sem_info = run_saved_experiment(
        client=client,
        dataset_name=DATASET_NAME,
        results_json_path=EVAL_DIR / "results_semantic.json",
        experiment_prefix="ragavision-semantic-baseline",
        description="Dense Semantic Vector Search baseline (all-MiniLM-L6-v2 + ChromaDB)",
    )

    hyb_info = run_saved_experiment(
        client=client,
        dataset_name=DATASET_NAME,
        results_json_path=EVAL_DIR / "results_hybrid.json",
        experiment_prefix="ragavision-hybrid-reranked",
        description="Hybrid RAG (Dense + BM25 + RRF + BAAI/bge-reranker-base Cross-Encoder)",
    )

    print("\n=== LangSmith Datasets & Experiments Logged ===")
    print(f"Dataset URL            : {dataset.url}")
    print(f"Semantic Experiment    : {sem_info['experiment_name']}")
    print(f"Semantic Experiment URL: {sem_info['url']}")
    print(f"Hybrid Experiment      : {hyb_info['experiment_name']}")
    print(f"Hybrid Experiment URL  : {hyb_info['url']}")


if __name__ == "__main__":
    main()
