"""
Synthesizes a golden RAG evaluation dataset using Ragas TestsetGenerator
over RAGA_DB_V3 (backend/raga_db.py) and any generated PDF reports in static/report_*.pdf.

Outputs:
- evaluation/golden_raga_eval.json
- evaluation/golden_raga_eval.csv

Usage:
    python evaluation/1_make_golden_dataset.py --size 25
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import RunConfig
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.testset import TestsetGenerator

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "evaluation"))
load_dotenv(BASE_DIR / ".env", override=False)

from backend.raga_db import RAGA_DB_V3
from ragas_llm import get_ragas_provider_builders

SWARA_NAMES = ["Sa", "re", "Re", "ga", "Ga", "Ma", "Ma'", "Pa", "dha", "Dha", "ni", "Ni"]


def _swara_list(indices: List[int]) -> List[str]:
    return [SWARA_NAMES[i] for i in indices if 0 <= i < len(SWARA_NAMES)]


def _bucket_for_time(time_label: str) -> str:
    t = time_label.lower()
    if any(k in t for k in ("dawn", "morning")):
        return "Dawn & Morning"
    if any(k in t for k in ("afternoon", "sunset")):
        return "Afternoon & Sunset"
    if any(k in t for k in ("evening", "night")):
        return "Evening & Night"
    return "Midnight & Seasonal"


def build_langchain_documents() -> List[Document]:
    """Convert RAGA_DB_V3 (grouped into 4 prahar buckets) and static/report_*.pdf into LangChain Documents."""
    docs: List[Document] = []
    grouped: dict[str, list[str]] = {}

    for raga_name, info in RAGA_DB_V3.items():
        allowed = ", ".join(_swara_list(info.get("notes", [])))
        forbidden = ", ".join(_swara_list(info.get("forbidden", []))) or "None"
        vadi = SWARA_NAMES[info["vadi"]] if info.get("vadi") is not None else "N/A"
        samvadi = SWARA_NAMES[info["samvadi"]] if info.get("samvadi") is not None else "N/A"
        pakads = "; ".join(" -> ".join(_swara_list(p)) for p in info.get("pakads", []))
        time_label = info.get("time", "Varies")
        optimal_time = info.get("optimal_time", "N/A")
        rasa = info.get("rasa", "Universal")

        section = (
            f"## Raga {raga_name}\n"
            f"Raga {raga_name} is performed during {time_label} ({optimal_time}) and evokes {rasa}. "
            f"Allowed Swaras: {allowed}. Vadi (dominant note): {vadi}. "
            f"Samvadi (sub-dominant note): {samvadi}. Forbidden (Varjya) Swaras: {forbidden}. "
            f"Characteristic Pakad phrases: {pakads}."
        )
        bucket = _bucket_for_time(time_label)
        grouped.setdefault(bucket, []).append(section)

    for bucket, sections in grouped.items():
        content = (
            f"# Hindustani Classical Ragas — {bucket} Prahar\n\n"
            + "\n\n".join(sections)
        )
        docs.append(
            Document(
                page_content=content,
                metadata={"source": "raga_db", "time": bucket, "filename": "theory"},
            )
        )

    static_dir = BASE_DIR / "static"
    if static_dir.exists():
        for pdf_path in sorted(static_dir.glob("report_*.pdf")):
            try:
                loader = PyPDFLoader(str(pdf_path))
                pdf_docs = loader.load()
                combined_text = "\n\n".join(
                    d.page_content.strip() for d in pdf_docs if d.page_content and d.page_content.strip()
                )
                if combined_text:
                    docs.append(
                        Document(
                            page_content=combined_text,
                            metadata={"source": "pdf_report", "filename": pdf_path.stem},
                        )
                    )
                print(f"[DATASET] Loaded {len(pdf_docs)} pages from {pdf_path.name}")
            except Exception as exc:
                print(f"[DATASET] Skipping {pdf_path.name}: {exc}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=100)
    return splitter.split_documents(docs)


def _build_groq_llm() -> LangchainLLMWrapper:
    return build_groq_ragas_llm(temperature=0.2)


def _build_openrouter_llm() -> LangchainLLMWrapper:
    return build_openrouter_ragas_llm(temperature=0.2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate golden RAG evaluation dataset using Ragas TestsetGenerator")
    parser.add_argument("--size", type=int, default=25, help="Number of synthetic Q&A pairs to generate (default: 25)")
    parser.add_argument("--max-docs", type=int, default=None, help="Optional cap on number of input documents")
    parser.add_argument(
        "--provider",
        choices=["auto", "groq", "openrouter"],
        default="auto",
        help="Cloud LLM provider for TestsetGenerator (default: auto = Groq with OpenRouter fallback)",
    )
    args = parser.parse_args()

    docs = build_langchain_documents()
    if args.max_docs is not None and args.max_docs > 0:
        docs = docs[: args.max_docs]
    print(f"[DATASET] Prepared {len(docs)} LangChain Documents for Ragas KnowledgeGraph synthesis.")

    embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    )
    run_config = RunConfig(timeout=180, max_retries=5, max_wait=60, max_workers=1)

    providers = get_ragas_provider_builders(temperature=0.2, provider=args.provider)

    dataset = None
    last_err = None
    for provider_name, llm_builder in providers:
        try:
            print(f"[DATASET] Trying Ragas TestsetGenerator with {provider_name}...")
            generator_llm = llm_builder()
            generator = TestsetGenerator(llm=generator_llm, embedding_model=embeddings)
            dataset = generator.generate_with_langchain_docs(
                docs,
                testset_size=args.size,
                run_config=run_config,
            )
            break
        except Exception as exc:
            last_err = exc
            print(f"[DATASET] {provider_name} failed ({exc}); falling back if available...")

    if dataset is None:
        raise RuntimeError(f"Ragas TestsetGenerator failed on all providers: {last_err}")

    df = dataset.to_pandas()
    out_dir = BASE_DIR / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "golden_raga_eval.csv"
    json_path = out_dir / "golden_raga_eval.json"

    df.to_csv(csv_path, index=False)
    records = df.to_dict(orient="records")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False, default=str)

    print(f"[DATASET] Saved {len(records)} Ragas-synthesized Q&A pairs:")
    print(f"  - JSON: {json_path}")
    print(f"  - CSV : {csv_path}")


if __name__ == "__main__":
    main()
