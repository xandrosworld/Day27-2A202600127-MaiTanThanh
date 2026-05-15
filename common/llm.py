"""LLM factory.

Supports the original OpenRouter/OpenAI-compatible path and direct Gemini API
keys from Google AI Studio.
"""

from __future__ import annotations

import os
from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI


def _provider() -> str:
    configured = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if configured:
        return configured
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    return "openrouter"


def get_llm(temperature: float = 0.2) -> Any:
    provider = _provider()

    if provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set - add it to .env or use LLM_PROVIDER=openrouter")
        model = os.environ.get("GEMINI_MODEL") or os.environ.get("LLM_MODEL") or "gemini-2.5-flash"
        if model.startswith("openai/"):
            model = "gemini-2.5-flash"
        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=temperature,
        )

    if provider in {"openrouter", "openai"}:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set - copy .env.example to .env")
        return ChatOpenAI(
            model=os.environ.get("LLM_MODEL", "openai/gpt-4o-mini"),
            base_url=os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
            api_key=api_key,
            temperature=temperature,
        )

    raise RuntimeError(
        f"Unsupported LLM_PROVIDER={provider!r}. Use 'gemini', 'openrouter', or 'openai'."
    )
