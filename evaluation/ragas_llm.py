"""
Shared Ragas LLM (Cloud API only: Groq primary with mid-run 429 key/model rotation
+ OpenRouter fallback, no RunnableWithFallbacks) and local HuggingFace embeddings.
"""

import asyncio
import os
import threading
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from ragas import RunConfig
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)

RUN_CONFIG = RunConfig(timeout=180, max_retries=5, max_wait=60, max_workers=1)


def _is_rate_limit(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "rate_limit" in msg or "rate limit" in msg


class SyncSafeLangchainLLMWrapper(LangchainLLMWrapper):
    """
    Runs synchronous generate_text in a worker thread for agenerate_text
    (avoiding Python 3.14 + nest_asyncio + anyio/sniffio errors) and rotates
    through fallback Cloud LLM builders on 429 rate-limit errors mid-run.
    """

    def __init__(
        self,
        langchain_llm,
        fallback_builders: Optional[List[Tuple[str, Callable[[], object]]]] = None,
    ):
        super().__init__(langchain_llm)
        self._fallback_builders = fallback_builders or []
        self._fb_index = 0
        self._lock = threading.Lock()

    def generate_text(self, prompt, n=1, temperature=None, stop=None, callbacks=None):
        while True:
            try:
                return super().generate_text(
                    prompt, n=n, temperature=temperature, stop=stop, callbacks=callbacks
                )
            except Exception as exc:
                if not _is_rate_limit(exc):
                    raise
                with self._lock:
                    if self._fb_index >= len(self._fallback_builders):
                        raise
                    label, builder = self._fallback_builders[self._fb_index]
                    self._fb_index += 1
                    print(f"[RagasLLM] Hit 429 rate limit; rotating to {label}...")
                    self.langchain_llm = builder()

    async def agenerate_text(self, prompt, n=1, temperature=None, stop=None, callbacks=None):
        return await asyncio.to_thread(
            self.generate_text,
            prompt,
            n=n,
            temperature=temperature,
            stop=stop,
            callbacks=callbacks,
        )


def _collect_groq_keys() -> List[str]:
    keys: List[str] = []
    for env_name in ("GROQ_API_KEY", "GROQ_API_KEY_2", "GROQ_API_KEY_3", "GROQ_API_KEY_4"):
        val = os.getenv(env_name, "").strip()
        if val and val not in keys:
            keys.append(val)
    extra = os.getenv("GROQ_API_KEYS", "").strip()
    if extra:
        for item in extra.split(","):
            k = item.strip()
            if k and k not in keys:
                keys.append(k)
    return keys


def _make_groq_chat(temperature: float, model_name: str, api_key: str) -> ChatGroq:
    return ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=temperature,
        max_retries=2,
    )


def build_groq_ragas_llm(
    temperature: float = 0.0,
    model_name: Optional[str] = None,
    key_index: int = 0,
) -> LangchainLLMWrapper:
    """Build a direct ChatGroq LangchainLLMWrapper with automatic mid-run 429 key/model rotation."""
    groq_keys = _collect_groq_keys()
    if not groq_keys:
        raise RuntimeError("GROQ_API_KEY is not set.")

    primary_model = model_name or os.getenv("RAGAS_GROQ_MODEL") or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    models = [primary_model]
    for m in ("qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"):
        if m not in models:
            models.append(m)

    # Order: rotate across keys for each model, starting from key_index
    ordered_pairs: List[Tuple[str, Callable[[], object]]] = []
    for m in models:
        for offset in range(len(groq_keys)):
            k_idx = (key_index + offset) % len(groq_keys)
            api_key = groq_keys[k_idx]
            ordered_pairs.append(
                (
                    f"Groq ({m} key#{k_idx + 1})",
                    lambda m=m, api_key=api_key: _make_groq_chat(temperature, m, api_key),
                )
            )

    _, first_builder = ordered_pairs[0]
    return SyncSafeLangchainLLMWrapper(
        first_builder(),
        fallback_builders=ordered_pairs[1:],
    )


def build_openrouter_ragas_llm(temperature: float = 0.0) -> LangchainLLMWrapper:
    """Build a direct OpenRouter ChatOpenAI LangchainLLMWrapper."""
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not openrouter_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set.")
    openrouter_model = os.getenv("OPENROUTER_MODEL", "openrouter/free")
    return SyncSafeLangchainLLMWrapper(
        ChatOpenAI(
            model=openrouter_model,
            api_key=openrouter_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=temperature,
            max_retries=3,
        )
    )


def get_ragas_provider_builders(
    temperature: float = 0.0,
    provider: str = "auto",
) -> List[Tuple[str, Callable[[], LangchainLLMWrapper]]]:
    """
    Return ordered (label, builder) pairs for outer try/except fallback (Cloud API ONLY).
    Starts on key#2 (fresh 99/100 quota) with qwen/qwen3.8-27b and rotates through all keys/models.
    """
    groq_builders: List[Tuple[str, Callable[[], LangchainLLMWrapper]]] = [
        (
            "Groq (rotating 3 keys x 3 models)",
            lambda: build_groq_ragas_llm(temperature=temperature, model_name="qwen/qwen3.8-27b", key_index=1),
        )
    ]
    openrouter_builder: List[Tuple[str, Callable[[], LangchainLLMWrapper]]] = [
        ("OpenRouter", lambda: build_openrouter_ragas_llm(temperature=temperature)),
    ]

    if provider == "groq":
        return groq_builders
    if provider == "openrouter":
        return openrouter_builder
    return groq_builders + openrouter_builder


def build_ragas_embeddings(model_name: str = "BAAI/bge-small-en-v1.5") -> LangchainEmbeddingsWrapper:
    """Build a zero-cost local HuggingFace embedding wrapper for Ragas."""
    return LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=model_name))
