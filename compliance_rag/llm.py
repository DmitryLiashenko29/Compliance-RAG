"""Single local LLM & Embeddings provider (Google Colab / local GPU & CPU).

What for?
Replaces 4 separate cloud providers (GigaChat, DeepSeek, OrcaRouter, OpenRouter)
with a single local lightweight Qwen setup:
  - Default backend ("huggingface"): loads Qwen directly via transformers +
    langchain-huggingface (works out-of-the-box on Google Colab T4 GPU or CPU,
    no external server needed).
  - Optional backend ("ollama"): connects to a local Ollama daemon if preferred.
"""
from __future__ import annotations

import functools
import json
import os
import re
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks emitted by Qwen3 reasoning models."""
    text = _THINK_RE.sub("", text)
    # Handle unclosed <think> if max_new_tokens cut off early
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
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


@functools.lru_cache(maxsize=2)
def get_llm(
    model_name: str | None = None,
    backend: str | None = None,
    max_new_tokens: int = 512,
) -> BaseChatModel:
    """Load the local lightweight chat model once and reuse across all graph nodes.

    Env vars:
      LOCAL_LLM_BACKEND: "huggingface" (default, ideal for Google Colab) | "ollama"
      LOCAL_LLM_MODEL:   HuggingFace repo id (default "Qwen/Qwen3-4B", or
                         "Qwen/Qwen3-1.7B" / "Qwen/Qwen3-0.6B" for low RAM/CPU)
    """
    backend = (backend or os.getenv("LOCAL_LLM_BACKEND", "huggingface")).lower().strip()

    if backend == "ollama":
        from langchain_ollama import ChatOllama

        chosen = model_name or os.getenv("LOCAL_LLM_MODEL", "qwen3:4b")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        extra_kwargs: dict[str, Any] = {}
        if "qwen3" in chosen.lower():
            extra_kwargs["reasoning"] = False
        return ChatOllama(
            model=chosen,
            base_url=base_url,
            temperature=0,
            num_predict=max_new_tokens,
            **extra_kwargs,
        )

    if backend != "huggingface":
        raise ValueError(f"Unsupported LOCAL_LLM_BACKEND={backend!r}. Use 'huggingface' or 'ollama'.")

    import torch
    from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    chosen = model_name or os.getenv("LOCAL_LLM_MODEL", "Qwen/Qwen3-4B")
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
    """Load local multilingual embeddings (default: Qwen/Qwen3-Embedding-0.6B)."""
    backend = (backend or os.getenv("LOCAL_EMBED_BACKEND", os.getenv("LOCAL_LLM_BACKEND", "huggingface"))).lower().strip()

    if backend == "ollama":
        from langchain_ollama import OllamaEmbeddings

        chosen = model_name or os.getenv("LOCAL_EMBED_MODEL", "qwen3-embedding:0.6b")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        return OllamaEmbeddings(model=chosen, base_url=base_url)

    import torch
    from langchain_huggingface import HuggingFaceEmbeddings

    chosen = model_name or os.getenv("LOCAL_EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B")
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
