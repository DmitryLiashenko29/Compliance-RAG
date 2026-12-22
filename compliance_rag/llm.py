"""Shared chat model and embeddings for the Compliance RAG agents."""
from __future__ import annotations

import functools
import json
import math
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAIError
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

_THINK_RE = re.compile(r"<(?:think|thinking|thought|reasoning)>.*?</(?:think|thinking|thought|reasoning)>", re.DOTALL | re.IGNORECASE)
_CLOSE_THINK_RE = re.compile(r"</(?:think|thinking|thought|reasoning)>", re.IGNORECASE)
_OPEN_THINK_RE = re.compile(r"<(?:think|thinking|thought|reasoning)>", re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove paired, orphan-closing, and unclosed <think> blocks emitted by Qwen3 models."""
    text = _THINK_RE.sub("", text)
    if _CLOSE_THINK_RE.search(text):
        text = _CLOSE_THINK_RE.split(text)[-1]
    open_m = _OPEN_THINK_RE.search(text)
    if open_m:
        text = text[: open_m.start()]
    return text.strip()


def extract_json(raw: str) -> dict[str, Any] | None:
    """Robustly parse a flat JSON object from a small (0.6B-4B) local LLM reply."""
    cleaned = strip_thinking(raw)
    fence = _FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


class LLMConfigurationError(ValueError):
    """Missing or invalid model settings."""


class ModelResponseError(ValueError):
    """The model service returned an unusable response."""


OPENROUTER_URL = "https://openrouter.ai/api/v1"
DEFAULT_CHAT_MODEL = "google/gemma-4-31b-it:free"
DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"
PROJECT_DIR = Path(__file__).resolve().parents[1]
_REMOTE_BACKENDS = {"openrouter", "openai_compatible"}


def load_project_env() -> None:
    load_dotenv(PROJECT_DIR / ".env")


def data_directory() -> Path:
    configured = os.getenv("COMPLIANCE_DATA_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    if embedding_backend() in _REMOTE_BACKENDS:
        return Path.home() / ".compliance-rag" / "data"
    return PROJECT_DIR / "data"


def chat_backend() -> str:
    return os.getenv("LOCAL_LLM_BACKEND", "").strip().lower() or "openrouter"


def chat_model_name(backend: str, agent: str | None = None) -> str:
    if agent and backend in _REMOTE_BACKENDS:
        override = os.getenv(f"{agent.upper()}_LLM_MODEL", "").strip()
        if override:
            return override
    if backend == "openrouter":
        return os.getenv("LLM_MODEL", "").strip() or DEFAULT_CHAT_MODEL
    default = {"ollama": "qwen3:4b", "huggingface": "Qwen/Qwen3-4B"}.get(backend, "")
    return os.getenv("LOCAL_LLM_MODEL", "").strip() or default


def embedding_backend() -> str:
    return os.getenv("LOCAL_EMBED_BACKEND", "").strip().lower() or chat_backend()


def embedding_model_name(backend: str) -> str:
    if backend == "openrouter":
        return os.getenv("EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL
    default = {
        "ollama": "qwen3-embedding:0.6b", "huggingface": "Qwen/Qwen3-Embedding-0.6B"
    }.get(backend, "")
    return os.getenv("LOCAL_EMBED_MODEL", "").strip() or default


def _base_url(value: str, setting: str) -> str:
    try:
        url = urlsplit(value)
        valid = (
            url.scheme in {"http", "https"} and bool(url.hostname)
            and url.username is None and not url.query and not url.fragment
            and not url.path.rstrip("/").endswith(("/chat/completions", "/embeddings"))
        )
        _ = url.port
    except ValueError:
        valid = False
    if not valid:
        raise LLMConfigurationError(f"Укажи базовый адрес API в {setting}, включая /v1.")
    return value


def _remote_settings(backend: str, *, embeddings: bool = False) -> tuple[str, str]:
    if backend == "openrouter":
        base_url = os.getenv("OPENROUTER_BASE_URL", OPENROUTER_URL).strip().rstrip("/")
        if base_url != OPENROUTER_URL:
            raise LLMConfigurationError(f"Укажи {OPENROUTER_URL} в OPENROUTER_BASE_URL.")
        key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not key:
            raise LLMConfigurationError("Укажи OPENROUTER_API_KEY в .env.")
        return base_url, key

    chat_url = os.getenv("LLM_BASE_URL", "http://127.0.0.1:8000/v1").strip().rstrip("/")
    embed_url = os.getenv("EMBED_BASE_URL", "").strip().rstrip("/") if embeddings else ""
    url = _base_url(embed_url or chat_url, "EMBED_BASE_URL" if embed_url else "LLM_BASE_URL")
    key = os.getenv("EMBED_API_KEY", "").strip() if embeddings else ""
    if not key and url == chat_url:
        key = os.getenv("LLM_API_KEY", "").strip()
    host = urlsplit(url).hostname or ""
    if url.startswith("https://openrouter.ai/") and not key:
        key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key and (host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".trycloudflare.com")):
        key = "local"
    if not key:
        name = "EMBED_API_KEY" if embeddings and url != chat_url else "LLM_API_KEY"
        raise LLMConfigurationError(f"Укажи {name} в .env.")
    return url, key


def _number(name: str, default: int | float, low: int | float, high: int | float) -> int | float:
    try:
        value = type(default)(os.getenv(name, str(default)))
        if math.isfinite(value) and low <= value <= high:
            return value
    except (ValueError, OverflowError):
        pass
    raise LLMConfigurationError(f"Укажи число от {low} до {high} в {name}.")


def provider_error_detail(exc: Exception) -> str | None:
    """Safe diagnostics shared by HTTP endpoints and evaluation CLIs."""
    if isinstance(exc, (LLMConfigurationError, ModelResponseError)):
        return str(exc)
    if isinstance(exc, APITimeoutError):
        return "API модели не успел ответить. Попробуй позже."
    if isinstance(exc, APIConnectionError):
        return "Не удалось подключиться к API модели. Проверь доступность сервиса."
    if isinstance(exc, APIStatusError):
        hint = {
            401: "Проверь ключ API.",
            402: "Проверь баланс и выбранную модель.",
            403: "Проверь права ключа и настройки провайдера.",
            404: "Проверь адрес API и идентификатор модели.",
            429: "Достигнут лимит запросов или модель перегружена. Попробуй позже.",
        }.get(exc.status_code, "Проверь доступность провайдера.")
        return f"API модели вернул HTTP {exc.status_code}. {hint}"
    if isinstance(exc, OpenAIError):
        return "API модели вернул некорректный ответ. Проверь доступность модели."
    return None


class _APIChatModel(ChatOpenAI):
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        try:
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        except json.JSONDecodeError:
            raise ModelResponseError("API чата вернул некорректный JSON.") from None

    def _create_chat_result(self, response, generation_info=None):
        try:
            result = super()._create_chat_result(response, generation_info)
        except (ValueError, AttributeError, KeyError, TypeError):
            raise ModelResponseError("API чата вернул некорректный ответ.") from None
        if not result.generations or not any(
            strip_thinking(str(g.message.text)) for g in result.generations
        ):
            raise ModelResponseError("API чата вернул пустой ответ. Попробуй ещё раз.")
        return result


class _APIEmbeddings(OpenAIEmbeddings):
    request_count: int = 0
    input_tokens: int | None = None

    def embed_documents(self, texts: list[str], chunk_size: int | None = None, **kwargs: Any) -> list[list[float]]:
        if not texts:
            return []
        limit = chunk_size or self.chunk_size
        params = {**self._invocation_params, **kwargs}
        vectors = []
        for offset in range(0, len(texts), limit):
            batch = texts[offset : offset + limit]
            self.request_count += 1
            try:
                response = self.client.create(input=batch, **params)
                result = response if isinstance(response, dict) else response.model_dump()
                rows = sorted(result["data"], key=lambda row: row["index"])
                if [row["index"] for row in rows] != list(range(len(batch))):
                    raise ValueError("Missing or repeated embedding index")
                vectors.extend(row["embedding"] for row in rows)
                usage = result.get("usage") or {}
                tokens = usage.get("prompt_tokens", usage.get("total_tokens"))
                if tokens is not None:
                    self.input_tokens = (self.input_tokens or 0) + tokens
            except (ValueError, KeyError, TypeError, AttributeError, IndexError):
                raise ModelResponseError("API эмбеддингов вернул некорректный ответ.") from None
        return vectors


@functools.lru_cache(maxsize=8)
def get_llm(
    model_name: str | None = None,
    backend: str | None = None,
    max_new_tokens: int | None = None,
) -> BaseChatModel:
    """Create the configured client. Local implementations are imported on demand."""
    backend = (backend or chat_backend()).strip().lower()
    chosen = model_name or chat_model_name(backend)

    if backend in _REMOTE_BACKENDS:
        base_url, api_key = _remote_settings(backend)
        if not chosen:
            raise LLMConfigurationError("Укажи LOCAL_LLM_MODEL в .env.")
        return _APIChatModel(
            model=chosen,
            base_url=base_url,
            api_key=api_key,
            temperature=_number("LLM_TEMPERATURE", 0.0, 0, 2),
            max_tokens=max_new_tokens or _number("LLM_MAX_TOKENS", 2048, 1, 200000),
            timeout=_number("LLM_TIMEOUT", 120.0, 1, 600),
            max_retries=_number("LLM_MAX_RETRIES", 2, 0, 3),
        )

    if max_new_tokens is None:
        max_new_tokens = _number("LLM_MAX_TOKENS", 4096 if backend == "ollama" else 768, 1, 200000)

    if backend == "ollama":
        from langchain_ollama import ChatOllama

        base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        if "qwen3" in chosen.lower():
            think_env = os.getenv("OLLAMA_THINK", "true").strip().lower()
            use_thinking = think_env not in {"0", "false", "no"}
            raw_ctx = os.getenv("OLLAMA_NUM_CTX", "8192").strip()
            num_ctx = int(raw_ctx) if raw_ctx.isdigit() and int(raw_ctx) > 0 else 8192
            return ChatOllama(
                model=chosen,
                base_url=base_url,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                num_ctx=num_ctx,
                num_predict=max_new_tokens,
                reasoning=use_thinking,
            )
        return ChatOllama(
            model=chosen,
            base_url=base_url,
            temperature=0,
            num_predict=max_new_tokens,
        )

    if backend != "huggingface":
        raise LLMConfigurationError("Неизвестный LOCAL_LLM_BACKEND. Используй openrouter, openai_compatible, ollama или huggingface.")

    import torch
    from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    has_cuda = torch.cuda.is_available()
    device_label = "CUDA" if has_cuda else "CPU"
    print(f"[Compliance RAG] Loading LLM '{chosen}' on {device_label} (first run downloads from HuggingFace)...", flush=True)
    if has_cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model_kwargs: dict[str, Any] = {"torch_dtype": dtype, "device_map": "auto"}
    else:
        model_kwargs = {"torch_dtype": torch.float32}

    tokenizer = AutoTokenizer.from_pretrained(chosen)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Disable Qwen3 long chain-of-thought by default so 4-node RAG stays fast on Colab
    if getattr(tokenizer, "chat_template", None) and "enable_thinking" in tokenizer.chat_template:
        orig_apply = tokenizer.apply_chat_template

        def _apply_no_think(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("enable_thinking", False)
            return orig_apply(*args, **kwargs)

        tokenizer.apply_chat_template = _apply_no_think  # type: ignore[method-assign]

    model = AutoModelForCausalLM.from_pretrained(chosen, **model_kwargs)
    gen_pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        return_full_text=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    hf_llm = HuggingFacePipeline(pipeline=gen_pipe)
    return ChatHuggingFace(llm=hf_llm, tokenizer=tokenizer)


def get_agent_llm(agent: str) -> BaseChatModel:
    return get_llm(model_name=chat_model_name(chat_backend(), agent))


@functools.lru_cache(maxsize=4)
def get_embeddings(
    model_name: str | None = None,
    backend: str | None = None,
) -> Embeddings:
    """Load embeddings for the configured backend."""
    backend = (backend or embedding_backend()).strip().lower()
    chosen = model_name or embedding_model_name(backend)

    if backend in _REMOTE_BACKENDS:
        base_url, api_key = _remote_settings(backend, embeddings=True)
        if not chosen:
            raise LLMConfigurationError("Укажи LOCAL_EMBED_MODEL в .env.")
        return _APIEmbeddings(
            model=chosen,
            base_url=base_url,
            api_key=api_key,
            check_embedding_ctx_length=False,
            chunk_size=16,
            request_timeout=_number("LLM_TIMEOUT", 120.0, 1, 600),
            max_retries=_number("LLM_MAX_RETRIES", 2, 0, 3),
        )

    if backend == "ollama":
        from langchain_ollama import OllamaEmbeddings

        base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        return OllamaEmbeddings(model=chosen, base_url=base_url)

    if backend != "huggingface":
        raise LLMConfigurationError("Неизвестный LOCAL_EMBED_BACKEND. Используй openrouter, openai_compatible, ollama или huggingface.")

    import torch
    from langchain_huggingface import HuggingFaceEmbeddings

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Compliance RAG] Loading embeddings '{chosen}' on {device.upper()} (first run downloads ~1.2 GB)...", flush=True)

    query_kwargs: dict[str, Any] = {"normalize_embeddings": True}
    if "qwen3-embedding" in chosen.lower():
        query_kwargs["prompt_name"] = "query"

    return HuggingFaceEmbeddings(
        model_name=chosen,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs=query_kwargs,
    )


def model_label(client: object) -> str:
    return str(getattr(client, "model_name", None) or getattr(client, "model", None) or type(client).__name__)


def embedding_identity(client: Embeddings) -> dict[str, str]:
    endpoint = getattr(client, "openai_api_base", None) or getattr(client, "base_url", None)
    if endpoint == OPENROUTER_URL:
        provider = "openrouter"
    else:
        provider = type(client).__module__.split(".")[0]
    return {"provider": provider, "model": model_label(client), "endpoint": endpoint or ""}


def embedding_usage(client: Embeddings) -> dict[str, int | None]:
    return {
        "embedding_api_calls": getattr(client, "request_count", None),
        "embedding_input_tokens": getattr(client, "input_tokens", None),
    }
