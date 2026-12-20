"""
Raga Vision — Hybrid RAG Engine (Dense + BM25 + RRF + Cross-Encoder)
====================================================================
Pipeline:
- Text Ingestion: PyPDFLoader -> RecursiveCharacterTextSplitter -> MiniLM Embeddings -> Chroma
- Retrieval: Dense (Chroma) + Sparse (BM25) -> RRF -> BAAI/bge-reranker-base (or Semantic baseline)
- LLM: UnifiedLLMClient (Groq primary w/ rotation -> OpenRouter -> HuggingFace)
- Observability: LangSmith @traceable + real latency/TTFT telemetry
"""

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable

try:
    from hybrid_retriever import HybridRetriever
    from llm_client import UnifiedLLMClient
except ImportError:
    from backend.hybrid_retriever import HybridRetriever
    from backend.llm_client import UnifiedLLMClient

BASE_DIR = Path(__file__).parent.parent
load_dotenv(BASE_DIR / ".env")

VECTORSTORE_DIR = str(Path(__file__).parent / "vectorstore_groq")


class RagaChatEngine:
    def __init__(self):
        print("[RAG] Initializing Hybrid RAG Engine (MiniLM + BM25 + BGE Reranker + UnifiedLLM)...")

        self.text_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

        self.text_store = Chroma(
            collection_name="raga_text",
            embedding_function=self.text_embeddings,
            persist_directory=VECTORSTORE_DIR,
        )

        self.hybrid_retriever = HybridRetriever(self.text_store)
        self.llm_client = UnifiedLLMClient()

        self.system_prompt = (
            "STRICT INSTRUCTIONS: You are a Hindustani Classical Music & Raga Vision Analysis Assistant.\n"
            "1. Answer DIRECTLY in the first sentence with no filler headers or preamble, using ONLY the provided context.\n"
            "2. Distinguish clearly between RAGA_DB_V3 theory entries ('Raga <Name>: ...') and the neural analysis PDF report ('[Raga Vision Neural Analysis Report ...]').\n"
            "3. For mood/rasa queries (e.g., Karuna/Compassion), explicitly map the rasa to EVERY matching raga in the retrieved context (naming each raga, its time/prahar, allowed/forbidden swaras, vadi/samvadi, and pakad phrases) rather than giving a generic description.\n"
            "4. For cross-document queries combining the neural report and theory (e.g., most_frequent note + Vadi), explicitly state BOTH: (a) the exact metric/note from the neural report (e.g., most_frequent: Dha in the Yaman vocal report), AND (b) the exact raga in the retrieved theory context whose Vadi matches that note (e.g., Raga Marwa with Vadi=Dha).\n"
            "5. NEVER invent claims, interpretations, or outside knowledge beyond the retrieved context.\n\n"
            "CONTEXT:\n{context}"
        )

        print("[RAG] Hybrid Engine ready.")

    def index_pdf(self, pdf_path: str, filename: str = "unknown", image_paths: List[str] = None):
        """Index PDF text and visual metadata."""
        print(f"[RAG] Indexing analysis: {filename}")
        results = {"text_chunks": 0, "image_chunks": 0}

        try:
            self.text_store.delete(where={"filename": filename})
            print(f"[RAG] Cleaned old chunks for {filename}")
        except Exception as e:
            print(f"[RAG] Skip cleanup: {e}")

        if os.path.exists(pdf_path):
            loader = PyPDFLoader(pdf_path)
            docs = loader.load()
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=150)
            splits = text_splitter.split_documents(docs)
            for idx, s in enumerate(splits):
                page_num = s.metadata.get("page", idx)
                header = f"[Raga Vision Neural Analysis Report - {filename} - Page {int(page_num) + 1}]\n"
                if not s.page_content.startswith("[Raga Vision Neural Analysis Report"):
                    s.page_content = header + s.page_content.strip()
                s.metadata.update({"filename": filename, "source": "pdf"})
            if splits:
                self.text_store.add_documents(splits)
            results["text_chunks"] = len(splits)

        if image_paths:
            for path in image_paths:
                try:
                    desc = self._get_image_description(path, filename)
                    doc = Document(
                        page_content=f"[Visual Analysis - {os.path.basename(path)}]: {desc}",
                        metadata={
                            "filename": filename,
                            "source": "visual",
                            "image_url": "/static/" + os.path.basename(path),
                        },
                    )
                    self.text_store.add_documents([doc])
                    results["image_chunks"] += 1
                except Exception as e:
                    print(f"[RAG] Error indexing visual {path}: {e}")

        print(f"[RAG] Indexed {filename}: {results['text_chunks']} text, {results['image_chunks']} visual chunks.")
        return {"status": "indexed", **results, "total_chunks": self.get_chunk_count()}

    def _get_image_description(self, image_path: str, filename: str) -> str:
        name = os.path.basename(image_path)
        if "spec_" in name:
            return f"Mel spectrogram for {filename}. Shows the distribution of acoustic energy. Typical of the raga's melodic movement."
        if "dash_" in name:
            return f"Analysis dashboard for {filename}. Contains swara prominence histogram, pitch contour graph, and overall confidence metrics."
        return f"Visual data for {filename}."

    @traceable(name="raga_rag_retrieve", run_type="retriever")
    def _retrieve(self, question: str, filename: Optional[str], mode: str, top_k: int = 6) -> List[Document]:
        if mode == "semantic":
            return self.hybrid_retriever.retrieve_semantic(question, filename=filename, top_k=top_k)
        return self.hybrid_retriever.retrieve_hybrid(question, filename=filename, fetch_k=12, top_k=top_k)

    @traceable(name="raga_rag_generate", run_type="llm")
    def _generate(self, question: str, context_text: str) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": self.system_prompt.format(context=context_text)},
            {"role": "user", "content": question},
        ]
        tokens: List[str] = []
        final_meta: Dict[str, Any] = {}
        for token, meta in self.llm_client.generate_stream(messages, temperature=0.0, max_tokens=512):
            if token:
                tokens.append(token)
            final_meta = meta
        return {
            "answer": "".join(tokens).strip(),
            "meta": final_meta,
        }

    @traceable(name="raga_rag_query", run_type="chain")
    def query(
        self,
        question: str,
        filename: Optional[str] = None,
        mode: str = "hybrid",
        return_metrics: bool = False,
    ) -> Dict[str, Any]:
        """
        Query the RAG engine using either 'hybrid' (Dense + BM25 + RRF + CrossEncoder)
        or 'semantic' (Dense-only ChromaDB) mode.
        """
        t_start = time.perf_counter()
        try:
            t_ret_start = time.perf_counter()
            context_docs = self._retrieve(question, filename=filename, mode=mode, top_k=6)
            retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

            context_text = "\n\n".join(doc.page_content for doc in context_docs)

            ttft_ms = 0.0
            total_llm_ms = 0.0
            provider = "unknown"
            model = "unknown"

            try:
                gen_res = self._generate(question, context_text)
                answer = gen_res["answer"]
                meta = gen_res.get("meta", {})
                ttft_ms = float(meta.get("ttft_ms", 0.0))
                total_llm_ms = float(meta.get("total_llm_ms", 0.0))
                provider = meta.get("provider", "unknown")
                model = meta.get("model", "unknown")
            except Exception as llm_err:
                print(f"[RAG] LLM Error: {llm_err}")
                answer = (
                    "⚠️ [API Connection Error] I couldn't reach the LLM. "
                    "However, I've retrieved the following relevant data:\n\n"
                )
                for i, doc in enumerate(context_docs):
                    answer += f"Chunk {i+1}: {doc.page_content[:300]}...\n\n"

            total_ms = (time.perf_counter() - t_start) * 1000.0

            sources = []
            images = []
            for doc in context_docs:
                m = doc.metadata
                sources.append({"section": m.get("source", "report"), "filename": m.get("filename", "unknown")})
                if "image_url" in m:
                    images.append(m["image_url"])

            result: Dict[str, Any] = {
                "answer": answer,
                "sources": sources,
                "related_images": list(set(images)),
            }
            if return_metrics:
                rerank_ms = float(getattr(self.hybrid_retriever, "last_rerank_ms", 0.0) or 0.0)
                result["retrieved_contexts"] = [d.page_content for d in context_docs]
                result["metrics"] = {
                    "mode": mode,
                    "retrieval_ms": round(retrieval_ms, 2),
                    "rerank_ms": round(rerank_ms, 2),
                    "ttft_ms": round(ttft_ms, 2),
                    "total_llm_ms": round(total_llm_ms, 2),
                    "total_ms": round(total_ms, 2),
                    "provider": provider,
                    "model": model,
                    "num_chunks": len(context_docs),
                }
            return result

        except Exception as e:
            print(f"[RAG] Error: {e}")
            err_res: Dict[str, Any] = {"answer": f"Error: {str(e)}", "sources": [], "related_images": []}
            if return_metrics:
                err_res["retrieved_contexts"] = []
                err_res["metrics"] = {
                    "mode": mode,
                    "retrieval_ms": 0.0,
                    "ttft_ms": 0.0,
                    "total_llm_ms": 0.0,
                    "total_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                    "provider": "error",
                    "model": "error",
                    "num_chunks": 0,
                }
            return err_res

    def index_raga_knowledge(self):
        """Seed the engine with structured raga musicology theory from RAGA_DB_V3."""
        if self.text_store._collection.count() > 10:
            return
        try:
            try:
                from raga_db import RAGA_DB_V3
            except ImportError:
                from backend.raga_db import RAGA_DB_V3

            kb_docs = []
            SN = ["Sa", "re", "Re", "ga", "Ga", "Ma", "Ma'", "Pa", "dha", "Dha", "ni", "Ni"]
            for name, info in RAGA_DB_V3.items():
                notes = [SN[n] for n in info.get("notes", [])]
                forbidden = [SN[n] for n in info.get("forbidden", [])]
                vadi = SN[info["vadi"]] if info.get("vadi") is not None else "N/A"
                samvadi = SN[info["samvadi"]] if info.get("samvadi") is not None else "N/A"
                pakads = [" -> ".join(SN[n] for n in p) for p in info.get("pakads", [])]
                text = (
                    f"Raga {name}: Allowed Swaras={', '.join(notes)}; "
                    f"Vadi={vadi}; Samvadi={samvadi}; "
                    f"Forbidden (Varjya) Swaras={', '.join(forbidden) if forbidden else 'None'}; "
                    f"Pakad phrases={'; '.join(pakads)}; "
                    f"Time={info.get('time')} ({info.get('optimal_time', 'N/A')}); "
                    f"Rasa={info.get('rasa')}."
                )
                kb_docs.append(Document(page_content=text, metadata={"source": "knowledge_base", "filename": "theory"}))
            self.text_store.add_documents(kb_docs)
            print(f"[RAG] Seeded {len(kb_docs)} raga theory entries.")
        except Exception as e:
            print(f"[RAG] Seed error: {e}")

    def get_chunk_count(self):
        return self.text_store._collection.count()
