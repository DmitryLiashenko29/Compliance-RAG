"""Shared chat model and embeddings for the Compliance RAG agents."""
from __future__ import annotations

import functools
import json
import os
import re
from typing import Any
from urllib.parse import urlsplit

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
    """Missing or invalid chat API settings."""


def chat_backend() -> str:
    return os.getenv("LOCAL_LLM_BACKEND", "openai_compatible").strip().lower()


def chat_model_name(backend: str) -> str:
    default = {"ollama": "qwen3:4b", "huggingface": "Qwen/Qwen3-4B"}.get(backend, "")
    return os.getenv("LOCAL_LLM_MODEL", "").strip() or default


def embedding_backend() -> str:
    default = "ollama" if chat_backend() == "ollama" else "huggingface"
    return os.getenv("LOCAL_EMBED_BACKEND", default).strip().lower()


def embedding_model_name(backend: str) -> str:
    default = "qwen3-embedding:0.6b" if backend == "ollama" else "Qwen/Qwen3-Embedding-0.6B"
    return os.getenv("LOCAL_EMBED_MODEL", "").strip() or default


@functools.lru_cache(maxsize=2)
def get_llm(
    model_name: str | None = None,
    backend: str | None = None,
    max_new_tokens: int = 768,
) -> BaseChatModel:
    """Load the shared chat client once for all graph nodes."""
    backend = (backend or chat_backend()).strip().lower()
    chosen = model_name or chat_model_name(backend)

    if backend == "openai_compatible":
        from langchain_openai import ChatOpenAI

        base_url = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
        api_key = os.getenv("LLM_API_KEY", "").strip()
        missing = [
            name for name, value in (
                ("LLM_BASE_URL", base_url),
                ("LOCAL_LLM_MODEL", chosen),
                ("LLM_API_KEY", api_key),
            ) if not value
        ]
        if missing:
            raise LLMConfigurationError("Заполни настройки API в .env — " + ", ".join(missing) + ".")
        try:
            url = urlsplit(base_url)
            valid_url = (
                url.scheme in {"http", "https"} and url.hostname
                and url.username is None and not url.query and not url.fragment
                and not url.path.rstrip("/").endswith("/chat/completions")
            )
        except ValueError:
            valid_url = False
        if not valid_url:
            raise LLMConfigurationError("Укажи базовый адрес API в LLM_BASE_URL, например https://провайдер/v1.")
        return ChatOpenAI(
            model=chosen,
            base_url=base_url,
            api_key=api_key,
            temperature=0,
            max_tokens=max_new_tokens,
            timeout=120,
            max_retries=2,
        )

    if backend == "ollama":
        from langchain_ollama import ChatOllama

        base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        if "qwen3" in chosen.lower():
            class _NoThinkChatOllama(ChatOllama):
                def _chat_params(self, messages: list[Any], stop: list[str] | None = None, **kwargs: Any) -> dict[str, Any]:
                    params = super()._chat_params(messages, stop=stop, **kwargs)
                    params["think"] = False
                    msgs = params.get("messages") or []
                    for msg in reversed(msgs):
                        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
                            if "/no_think" not in msg["content"]:
                                msg["content"] = f"{msg['content']}\n/no_think"
                            break
                    return params

            return _NoThinkChatOllama(
                model=chosen,
                base_url=base_url,
                temperature=0,
                num_predict=max_new_tokens,
                reasoning=False,
            )
        return ChatOllama(
            model=chosen,
            base_url=base_url,
            temperature=0,
            num_predict=max_new_tokens,
        )

    if backend != "huggingface":
        raise ValueError(
            f"Unsupported LOCAL_LLM_BACKEND={backend!r}. Use 'huggingface', 'ollama', or 'openai_compatible'."
        )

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


@functools.lru_cache(maxsize=2)
def get_embeddings(
    model_name: str | None = None,
    backend: str | None = None,
) -> Embeddings:
    """Load embeddings, keeping local Qwen as the default in API chat mode."""
    backend = (backend or embedding_backend()).strip().lower()
    chosen = model_name or embedding_model_name(backend)

    if backend == "openai_compatible":
        from langchain_openai import OpenAIEmbeddings

        base_url = os.getenv("EMBED_BASE_URL", os.getenv("LLM_BASE_URL", "http://127.0.0.1:8000/v1")).rstrip("/")
        api_key = os.getenv("EMBED_API_KEY", os.getenv("LLM_API_KEY", "local"))
        return OpenAIEmbeddings(
            model=chosen,
            base_url=base_url,
            api_key=api_key,
            check_embedding_ctx_length=False,
            request_timeout=60,
            max_retries=2,
        )

    if backend == "ollama":
        from langchain_ollama import OllamaEmbeddings

        base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        return OllamaEmbeddings(model=chosen, base_url=base_url)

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
