import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent.parent
load_dotenv(BASE_DIR / ".env")


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    status_code = getattr(exc, "status_code", None)
    return status_code == 429 or "429" in msg or "rate limit" in msg or "rate_limit" in msg


def _extract_json_block(text: str) -> str:
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    start_obj = cleaned.find("{")
    start_arr = cleaned.find("[")
    starts = [i for i in (start_obj, start_arr) if i != -1]
    if starts:
        start = min(starts)
        end_obj = cleaned.rfind("}")
        end_arr = cleaned.rfind("]")
        end = max(end_obj, end_arr)
        if end > start:
            cleaned = cleaned[start : end + 1]
    return cleaned


class UnifiedLLMClient:
    """
    Unified LLM client with Groq API key rotation, exponential backoff on 429s,
    and automatic fallback to OpenRouter and Hugging Face Inference API.
    """

    GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    GROQ_FALLBACK_MODELS = [
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
    ]
    OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it:free")
    OPENROUTER_FALLBACK_MODELS = [
        "google/gemma-4-31b-it:free",
        "nvidia/nemotron-3.5-lightning:free",
        "z-ai/glm-5.3:free",
    ]
    OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
    HF_MODEL = os.getenv("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct")

    def __init__(self):
        self.groq_keys: List[str] = self._collect_groq_keys()
        self.openrouter_key: Optional[str] = os.getenv("OPENROUTER_API_KEY")
        self.hf_token: Optional[str] = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        self._groq_idx: int = 0

    def _collect_groq_keys(self) -> List[str]:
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

    def _rotate_groq_key(self) -> None:
        if self.groq_keys:
            self._groq_idx = (self._groq_idx + 1) % len(self.groq_keys)

    def _stream_groq(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
        from groq import Groq

        if not self.groq_keys:
            raise RuntimeError("No GROQ_API_KEY configured.")

        backoff_delays = [0.0, 0.25, 0.5, 1.0]
        last_err: Optional[Exception] = None
        models_to_try = [self.GROQ_MODEL] + [m for m in self.GROQ_FALLBACK_MODELS if m != self.GROQ_MODEL]

        for model_name in models_to_try:
            for attempt in range(max(len(self.groq_keys), len(backoff_delays))):
                key = self.groq_keys[self._groq_idx]
                client = Groq(api_key=key)
                t0 = time.perf_counter()
                ttft_ms: Optional[float] = None
                emitted = False

                try:
                    stream = client.chat.completions.create(
                        model=model_name,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        stream=True,
                    )
                    for chunk in stream:
                        delta = chunk.choices[0].delta.content if chunk.choices else None
                        if delta:
                            if ttft_ms is None:
                                ttft_ms = (time.perf_counter() - t0) * 1000.0
                            emitted = True
                            yield delta, {
                                "provider": "groq",
                                "model": model_name,
                                "ttft_ms": round(ttft_ms, 2),
                                "total_llm_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                                "done": False,
                            }
                    total_ms = (time.perf_counter() - t0) * 1000.0
                    yield "", {
                        "provider": "groq",
                        "model": model_name,
                        "ttft_ms": round(ttft_ms if ttft_ms is not None else total_ms, 2),
                        "total_llm_ms": round(total_ms, 2),
                        "done": True,
                    }
                    return
                except Exception as exc:
                    last_err = exc
                    if emitted:
                        raise
                    if _is_rate_limit_error(exc):
                        self._rotate_groq_key()
                        # Rotate immediately across keys first; cap any backoff <= 1.0s
                        if attempt + 1 >= len(self.groq_keys):
                            delay = min(1.0, backoff_delays[min(attempt, len(backoff_delays) - 1)])
                            if delay > 0:
                                time.sleep(delay)
                        continue
                    self._rotate_groq_key()
                    if attempt + 1 >= len(self.groq_keys):
                        break

        raise RuntimeError(f"All Groq keys/models exhausted: {last_err}")

    def _stream_openrouter(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
        from openai import OpenAI

        if not self.openrouter_key:
            raise RuntimeError("No OPENROUTER_API_KEY configured.")

        client = OpenAI(base_url=self.OPENROUTER_BASE_URL, api_key=self.openrouter_key)
        models_to_try = [self.OPENROUTER_MODEL] + [
            m for m in self.OPENROUTER_FALLBACK_MODELS if m != self.OPENROUTER_MODEL
        ]
        last_err: Optional[Exception] = None

        for model_name in models_to_try:
            t0 = time.perf_counter()
            ttft_ms: Optional[float] = None
            emitted = False
            try:
                stream = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                )
                for chunk in stream:
                    delta = chunk.choices[0].delta.content if chunk.choices else None
                    if delta:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        emitted = True
                        yield delta, {
                            "provider": "openrouter",
                            "model": model_name,
                            "ttft_ms": round(ttft_ms, 2),
                            "total_llm_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                            "done": False,
                        }
                total_ms = (time.perf_counter() - t0) * 1000.0
                yield "", {
                    "provider": "openrouter",
                    "model": model_name,
                    "ttft_ms": round(ttft_ms if ttft_ms is not None else total_ms, 2),
                    "total_llm_ms": round(total_ms, 2),
                    "done": True,
                }
                return
            except Exception as exc:
                last_err = exc
                if emitted:
                    raise
                continue

        raise RuntimeError(f"All OpenRouter models failed: {last_err}")

    def _stream_huggingface(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
        from huggingface_hub import InferenceClient

        if not self.hf_token:
            raise RuntimeError("No HF_TOKEN configured.")

        client = InferenceClient(self.HF_MODEL, token=self.hf_token)
        t0 = time.perf_counter()
        response = client.chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=max(temperature, 0.01),
        )
        text = response.choices[0].message.content or ""
        total_ms = (time.perf_counter() - t0) * 1000.0
        if text:
            yield text, {
                "provider": "huggingface",
                "model": self.HF_MODEL,
                "ttft_ms": round(total_ms, 2),
                "total_llm_ms": round(total_ms, 2),
                "done": False,
            }
        yield "", {
            "provider": "huggingface",
            "model": self.HF_MODEL,
            "ttft_ms": round(total_ms, 2),
            "total_llm_ms": round(total_ms, 2),
            "done": True,
        }

    def generate_stream(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> Generator[Tuple[str, Dict[str, Any]], None, None]:
        """
        Stream completion tokens with accurate TTFT and total LLM latency tracking.
        Yields (token, meta) tuples.
        """
        errors: List[str] = []
        providers = [
            ("groq", self._stream_groq),
            ("openrouter", self._stream_openrouter),
            ("huggingface", self._stream_huggingface),
        ]

        for name, fn in providers:
            try:
                for token, meta in fn(messages, temperature, max_tokens):
                    yield token, meta
                return
            except Exception as exc:
                errors.append(f"{name}: {exc}")
                continue

        raise RuntimeError(f"All LLM providers failed -> {' | '.join(errors)}")

    def generate_text(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> Tuple[str, Dict[str, Any]]:
        """Collects full text and final latency metadata from generate_stream."""
        parts: List[str] = []
        final_meta: Dict[str, Any] = {}
        for token, meta in self.generate_stream(messages, temperature=temperature, max_tokens=max_tokens):
            if token:
                parts.append(token)
            final_meta = meta
        return "".join(parts).strip(), final_meta

    def generate_json(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
        max_retries: int = 3,
    ) -> Any:
        """
        Generate strictly valid JSON output with automatic retry on parse errors.
        """
        json_messages = list(messages)
        if json_messages and json_messages[0].get("role") == "system":
            json_messages[0] = {
                "role": "system",
                "content": json_messages[0]["content"]
                + "\n\nRespond ONLY with valid JSON. Do not include markdown fences or extra prose.",
            }
        else:
            json_messages.insert(
                0,
                {
                    "role": "system",
                    "content": "Respond ONLY with valid JSON. Do not include markdown fences or extra prose.",
                },
            )

        last_error: Optional[Exception] = None
        for attempt in range(max_retries):
            raw_text, _ = self.generate_text(
                json_messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            try:
                extracted = _extract_json_block(raw_text)
                return json.loads(extracted)
            except Exception as exc:
                last_error = exc
                json_messages = json_messages + [
                    {"role": "assistant", "content": raw_text},
                    {
                        "role": "user",
                        "content": f"Your previous response was not valid JSON ({exc}). Return ONLY valid JSON.",
                    },
                ]
                time.sleep(0.5 * (attempt + 1))

        raise ValueError(f"Failed to produce valid JSON after {max_retries} attempts: {last_error}")
