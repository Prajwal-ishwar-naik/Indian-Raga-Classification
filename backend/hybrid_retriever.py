import re
from typing import Any, Dict, List, Optional, Tuple
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

try:
    from raga_db import RAGA_DB_V3
except ImportError:
    from backend.raga_db import RAGA_DB_V3

_RERANKER_SINGLETON = None


def get_cross_encoder():
    """Lazy-load BAAI/bge-reranker-base once as a module-level singleton."""
    global _RERANKER_SINGLETON
    if _RERANKER_SINGLETON is None:
        from sentence_transformers import CrossEncoder
        _RERANKER_SINGLETON = CrossEncoder("BAAI/bge-reranker-base")
    return _RERANKER_SINGLETON


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9']+", (text or "").lower())


_TYPO_MAP = {
    "whitch": "which",
    "perfromed": "performed",
    "perfrom": "perform",
    "afternon": "afternoon",
    "aftern": "afternoon",
    "aftr": "afternoon",
    "eveneing": "evening",
    "evning": "evening",
    "mornng": "morning",
    "explan": "explain",
    "compasion": "compassion",
    "assocaited": "associated",
    "includng": "including",
    "charactristic": "characteristic",
    "characteristi": "characteristic",
    "diffrs": "differs",
    "whats": "what is",
    "durin": "during",
}

_SYNONYM_EXPANSIONS = {
    "monsoon": "Rainy Season Monsoon evenings",
    "afternoon": "Afternoon 1-5 PM",
    "night": "Night 9 PM-12 AM",
    "dawn": "Dawn 4-6 AM",
    "sunset": "Sunset 5-7 PM",
    "compassion": "Karuna",
    "bhakti": "Bhakti Devotion",
    "devotion": "Bhakti Devotion",
    "love": "Shringar",
    "courage": "Veera",
    "veera": "Veera Courage",
    "neural": "Neural Feature Extraction Grid most_frequent",
}

_TIME_KEYWORDS = {
    "dawn": "Dawn",
    "morning": "Morning",
    "afternoon": "Afternoon",
    "sunset": "Sunset",
    "evening": "Evening",
    "night": "Night",
    "midnight": "Midnight",
    "monsoon": "Rainy Season",
    "rainy": "Rainy Season",
    "spring": "Spring",
}

_RASA_KEYWORDS = {
    "shanta": ("shanta", "peace"),
    "peace": ("shanta", "peace"),
    "karuna": ("karuna", "compassion"),
    "compassion": ("karuna", "compassion"),
    "shringar": ("shringar", "love", "romance"),
    "love": ("shringar", "love"),
    "romance": ("romance", "shringar"),
    "bhakti": ("bhakti", "devotion"),
    "devotion": ("bhakti", "devotion"),
    "veera": ("veera", "courage"),
    "courage": ("veera", "courage"),
    "gambhir": ("gambhir", "gravity"),
    "sorrow": ("sorrow", "melancholy"),
    "joy": ("joy", "happiness"),
    "happiness": ("happiness", "joy"),
    "separation": ("separation",),
}

_NEURAL_TRIGGERS = (
    "neural",
    "report",
    "audio",
    "bpm",
    "most frequent",
    "most_frequent",
    "feature extraction",
    "calm score",
    "energy score",
)


def _normalize_and_expand_query(query: str) -> Tuple[str, str]:
    """Return (cleaned_query, expanded_query) with typo fixes and domain synonyms."""
    cleaned = query or ""
    for bad, good in _TYPO_MAP.items():
        cleaned = re.sub(rf"\b{re.escape(bad)}\b", good, cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\baftern\w*", "afternoon", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bperfrom\w*", "perform", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\beve\b", "evening", cleaned, flags=re.IGNORECASE)

    expansions: List[str] = []
    q_low = cleaned.lower()
    for term, extra in _SYNONYM_EXPANSIONS.items():
        if re.search(rf"\b{re.escape(term)}\b", q_low):
            expansions.append(extra)

    expanded = f"{cleaned} {' '.join(expansions)}".strip() if expansions else cleaned
    return cleaned, expanded


def _is_neural_query(cleaned_query: str) -> bool:
    q_low = cleaned_query.lower()
    return any(t in q_low for t in _NEURAL_TRIGGERS)


def _extract_time_and_rasa(cleaned_query: str) -> Tuple[List[str], List[str]]:
    q_low = cleaned_query.lower()
    times = list(dict.fromkeys(v for k, v in _TIME_KEYWORDS.items() if re.search(rf"\b{re.escape(k)}\b", q_low)))
    rasas: List[str] = []
    for k, vals in _RASA_KEYWORDS.items():
        if re.search(rf"\b{re.escape(k)}\b", q_low):
            rasas.extend(vals)
    return times, list(dict.fromkeys(rasas))


def _extract_exact_ragas(cleaned_query: str) -> List[str]:
    q_low = cleaned_query.lower()
    matched: List[str] = []
    for raga_name in RAGA_DB_V3.keys():
        r_low = raga_name.lower()
        r_spaced = r_low.replace("_", " ")
        if re.search(rf"\b{re.escape(r_low)}\b", q_low) or re.search(rf"\b{re.escape(r_spaced)}\b", q_low):
            matched.append(raga_name)
    return matched


def _doc_key(doc: Document) -> Tuple[str, str]:
    return (doc.page_content.strip(), str(doc.metadata.get("filename", "")))


class HybridRetriever:
    """
    Hybrid Dense (Chroma) + Sparse (BM25Okapi) retriever with
    Reciprocal Rank Fusion (RRF), BAAI/bge-reranker-base CrossEncoder reranking,
    and active-PDF source balancing.
    """

    def __init__(self, text_store: Any):
        self.text_store = text_store
        self._bm25_cache: Dict[Tuple[Tuple[str, ...], int], Tuple[BM25Okapi, List[Document]]] = {}
        self.last_rerank_ms: float = 0.0

    def _scope_filter(self, filename: Optional[str]) -> Optional[Dict[str, Any]]:
        if filename:
            return {"filename": {"$in": [filename, "theory"]}}
        return None

    def _scope_key(self, filename: Optional[str]) -> Tuple[str, ...]:
        if filename:
            return tuple(sorted({filename, "theory"}))
        return ("all",)

    def _get_bm25_index(self, filename: Optional[str]) -> Tuple[Optional[BM25Okapi], List[Document]]:
        scope = self._scope_key(filename)
        total_count = self.text_store._collection.count()
        cache_key = (scope, total_count)

        if cache_key in self._bm25_cache:
            return self._bm25_cache[cache_key]

        where_filter = self._scope_filter(filename)
        raw = (
            self.text_store._collection.get(where=where_filter, include=["documents", "metadatas"])
            if where_filter is not None
            else self.text_store._collection.get(include=["documents", "metadatas"])
        )
        docs_text = raw.get("documents") or []
        metas = raw.get("metadatas") or []

        docs: List[Document] = []
        tokenized_corpus: List[List[str]] = []
        for text, meta in zip(docs_text, metas):
            if not text:
                continue
            docs.append(Document(page_content=text, metadata=meta or {}))
            tokenized_corpus.append(_tokenize(text))

        if not docs:
            return None, []

        bm25 = BM25Okapi(tokenized_corpus)
        # Keep cache bounded
        if len(self._bm25_cache) > 8:
            self._bm25_cache.clear()
        self._bm25_cache[cache_key] = (bm25, docs)
        return bm25, docs

    def retrieve_semantic(
        self,
        query: str,
        filename: Optional[str] = None,
        top_k: int = 6,
    ) -> List[Document]:
        """Dense-only ChromaDB baseline retrieval."""
        where_filter = self._scope_filter(filename)
        try:
            docs = self.text_store.similarity_search(query, k=top_k, filter=where_filter)
        except Exception:
            docs = self.text_store.similarity_search(query, k=top_k)
        return docs

    def _rerank_docs(self, query: str, docs: List[Document]) -> List[Document]:
        import time
        if len(docs) <= 1:
            self.last_rerank_ms = 0.0
            return docs
        t0 = time.perf_counter()
        try:
            reranker = get_cross_encoder()
            pairs = [(query, d.page_content) for d in docs]
            ce_scores = [float(s) for s in reranker.predict(pairs)]
            self.last_rerank_ms = (time.perf_counter() - t0) * 1000.0
            return [doc for doc, _ in sorted(zip(docs, ce_scores), key=lambda x: x[1], reverse=True)]
        except Exception as e:
            self.last_rerank_ms = (time.perf_counter() - t0) * 1000.0
            print(f"[HYBRID] CrossEncoder fallback to original order: {e}")
            return docs

    def retrieve_hybrid(
        self,
        query: str,
        filename: Optional[str] = None,
        fetch_k: int = 12,
        top_k: int = 6,
    ) -> List[Document]:
        self.last_rerank_ms = 0.0
        """
        1. Query normalization + typo/synonym expansion
        2. Priority 1: Exact named ragas (non-neural) -> return ONLY those exact N RAGA_DB_V3 chunks
        3. Priority 2: Neural report queries -> return top 1 PDF chunk + top 1 RAGA_DB_V3 chunk
        4. Priority 3: Time/Rasa category queries -> return ONLY matching RAGA_DB_V3 chunks
        5. Fallback: Dense + BM25 + RRF + BGE Cross-Encoder reranking
        """
        cleaned_query, expanded_query = _normalize_and_expand_query(query)
        where_filter = self._scope_filter(filename)
        _, scoped_docs = self._get_bm25_index(filename)

        # Priority 1: Specific Named Raga(s) (checked FIRST before time/mood keywords)
        exact_ragas = _extract_exact_ragas(cleaned_query)
        neural_query = _is_neural_query(cleaned_query)

        if exact_ragas and not neural_query and scoped_docs:
            exact_docs: List[Document] = []
            for raga_name in exact_ragas:
                prefix = f"Raga {raga_name}:"
                for d in scoped_docs:
                    if d.page_content.startswith(prefix):
                        exact_docs.append(d)
                        break
            if exact_docs:
                return self._rerank_docs(cleaned_query, exact_docs)

        # Priority 2: Neural Report cross-document queries -> exact PDF chunk + exact RAGA_DB_V3 chunk
        if neural_query and scoped_docs and not filename:
            pdf_docs = [d for d in scoped_docs if d.metadata.get("source") == "pdf"]
            kb_docs = [d for d in scoped_docs if d.metadata.get("source") != "pdf"]
            q_low = cleaned_query.lower()

            # Select best PDF chunk: Page 3 (Neural Feature Extraction Grid) or Page 2 (Therapy & Wellness Profile)
            top_pdf: List[Document] = []
            if any(w in q_low for w in ("most frequent", "most_frequent", "feature extraction", "vadi", "bpm", "pitch")):
                top_pdf = [d for d in pdf_docs if "NEURAL FEATURE EXTRACTION GRID" in d.page_content][:1]
            elif any(w in q_low for w in ("mood", "emotional", "wellness", "therapy", "calm", "profiling")):
                top_pdf = [d for d in pdf_docs if "THERAPY & WELLNESS PROFILE" in d.page_content][:1]
            if not top_pdf:
                top_pdf = self._rerank_docs(cleaned_query, pdf_docs)[:1]

            # Select exact matching RAGA_DB_V3 chunk
            top_kb: List[Document] = []
            if exact_ragas:
                for raga_name in exact_ragas:
                    prefix = f"Raga {raga_name}:"
                    top_kb.extend([d for d in kb_docs if d.page_content.startswith(prefix)][:1])
            elif top_pdf and "vadi" in q_low:
                m = re.search(r"most_frequent:\s*([A-Za-z']+)", top_pdf[0].page_content)
                if m:
                    vadi_tag = f"Vadi={m.group(1)};"
                    top_kb = [d for d in kb_docs if vadi_tag in d.page_content][:1]
            if not top_kb:
                top_kb = self._rerank_docs(expanded_query, kb_docs)[:1]

            return top_pdf + top_kb

        # Priority 3: Time (Prahar) and/or Rasa (Mood) category queries
        req_times, req_rasas = _extract_time_and_rasa(cleaned_query)
        if (req_times or req_rasas) and scoped_docs and not filename:
            def _matches(raga_info: Dict[str, Any], require_both: bool) -> bool:
                t_ok = (raga_info.get("time", "") in req_times) if req_times else True
                r_low = str(raga_info.get("rasa", "")).lower()
                r_ok = any(rv in r_low for rv in req_rasas) if req_rasas else True
                if require_both and req_times and req_rasas:
                    return t_ok and r_ok
                if req_times and req_rasas:
                    return t_ok or r_ok
                return t_ok and r_ok

            matched_ragas = [name for name, info in RAGA_DB_V3.items() if _matches(info, require_both=True)]
            if not matched_ragas and req_times and req_rasas:
                matched_ragas = [name for name, info in RAGA_DB_V3.items() if _matches(info, require_both=False)]

            if matched_ragas:
                cat_docs = []
                for name in matched_ragas:
                    prefix = f"Raga {name}:"
                    for d in scoped_docs:
                        if d.page_content.startswith(prefix):
                            cat_docs.append(d)
                            break
                if cat_docs:
                    return self._rerank_docs(cleaned_query, cat_docs)

        # Fallback: Dense (fetch_k=20) + BM25 + RRF + BGE Reranking
        try:
            if where_filter is not None:
                dense_hits = self.text_store.similarity_search(expanded_query, k=fetch_k, filter=where_filter)
            else:
                dense_hits = self.text_store.similarity_search(expanded_query, k=fetch_k)
        except Exception:
            dense_hits = self.text_store.similarity_search(expanded_query, k=fetch_k)

        bm25, scoped_docs = self._get_bm25_index(filename)
        sparse_hits: List[Document] = []
        if bm25 is not None and scoped_docs:
            q_tokens = _tokenize(expanded_query)
            scores = bm25.get_scores(q_tokens)
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:fetch_k]
            sparse_hits = [scoped_docs[i] for i in top_indices if scores[i] > 0]

        rrf_scores: Dict[Tuple[str, str], float] = {}
        doc_map: Dict[Tuple[str, str], Document] = {}

        for rank, doc in enumerate(dense_hits):
            key = _doc_key(doc)
            doc_map[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (60 + rank + 1))

        for rank, doc in enumerate(sparse_hits):
            key = _doc_key(doc)
            doc_map[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (60 + rank + 1))

        if not doc_map:
            return []

        fused_keys = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)
        fused_docs = [doc_map[k] for k in fused_keys[:fetch_k]]
        reranked = self._rerank_docs(cleaned_query, fused_docs)

        if not filename:
            return reranked[:top_k]

        active_chunks = [d for d in reranked if d.metadata.get("filename") == filename]
        if len(active_chunks) < 2:
            extra_active = [
                d for d in scoped_docs
                if d.metadata.get("filename") == filename and _doc_key(d) not in {_doc_key(x) for x in active_chunks}
            ]
            active_chunks.extend(extra_active[: max(0, 2 - len(active_chunks))])

        selected: List[Document] = []
        seen = set()
        for d in active_chunks[:2] + reranked:
            if len(selected) >= top_k:
                break
            k = _doc_key(d)
            if k not in seen:
                selected.append(d)
                seen.add(k)

        return selected
