"""
Модуль конфігурації та ініціалізації LLM (Google Gemini).
Зчитує API-ключ та назву моделі виключно зі змінних середовища (.env)
та забезпечує розумну ротацію/fallback між моделями Gemini при 503/429 збоях.
"""

from __future__ import annotations

import asyncio
import os
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import PrivateAttr

# Шлях до кореня проєкту та файлу .env
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

# Завантажуємо змінні середовища з .env
load_dotenv(dotenv_path=ENV_PATH, override=False)

DEFAULT_GEMINI_MODEL = "gemini-flash-lite-latest"
DEFAULT_FALLBACK_MODELS = (
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
)

# Кеш моделей, що повернули 429 (вичерпана добова квота Free Tier), щоб миттєво пропускати їх
_EXHAUSTED_MODELS: set[str] = set()


def _is_quota_exhausted(exc: Exception) -> bool:
    text = str(exc)
    return "429" in text and ("RESOURCE_EXHAUSTED" in text or "Quota exceeded" in text)


def get_gemini_api_key() -> str:
    """Повертає API-ключ Gemini зі змінних середовища або кидає ValueError."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Не знайдено GEMINI_API_KEY у змінних середовища або файлі .env. "
            "Скопіюйте .env.example у .env і вкажіть дійсний ключ."
        )
    return api_key


def get_gemini_model_name(override_model: str | None = None) -> str:
    """Повертає назву моделі Gemini з аргументу або .env."""
    return override_model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)


def _build_single_gemini_client(
    model_name: str,
    api_key: str,
    temperature: float | None,
    timeout_sec: float = 20.0,
) -> ChatGoogleGenerativeAI:
    http_opts = genai_types.HttpOptions(
        timeout=int(timeout_sec * 1000),
        retry_options=genai_types.HttpRetryOptions(attempts=1),
    )
    sdk_client = genai.Client(api_key=api_key, http_options=http_opts)
    kwargs: dict[str, Any] = {
        "model": model_name,
        "client": sdk_client,
        "max_retries": 0,
        "timeout": timeout_sec,
    }
    if temperature is not None and "flash-lite" not in model_name and "3.6-flash" not in model_name:
        kwargs["temperature"] = temperature
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return ChatGoogleGenerativeAI(**kwargs)


class _RetryFallbackRunnable(Runnable[Any, Any]):
    """
    Обгортка Runnable, що циклічно перемикається між резервними моделями Gemini,
    миттєво пропускаючи моделі з вичерпаною квотою (429) і швидко повторюючи при 503.
    """

    def __init__(
        self,
        candidates: list[tuple[str, Runnable[Any, Any]]],
        rounds: int = 6,
        backoff_sec: float = 2.0,
    ) -> None:
        self._candidates = candidates
        self._rounds = rounds
        self._backoff_sec = backoff_sec

    def invoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:  # noqa: A002
        last_exc: Exception | None = None
        for round_idx in range(self._rounds):
            for model_name, candidate in self._candidates:
                if model_name in _EXHAUSTED_MODELS:
                    continue
                try:
                    return candidate.invoke(input, config=config, **kwargs)
                except Exception as exc:
                    last_exc = exc
                    if _is_quota_exhausted(exc):
                        _EXHAUSTED_MODELS.add(model_name)
            if round_idx < self._rounds - 1:
                time.sleep(min(10.0, self._backoff_sec * (round_idx + 1)))
        assert last_exc is not None
        raise last_exc

    async def ainvoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:  # noqa: A002
        last_exc: Exception | None = None
        for round_idx in range(self._rounds):
            for model_name, candidate in self._candidates:
                if model_name in _EXHAUSTED_MODELS:
                    continue
                try:
                    return await candidate.ainvoke(input, config=config, **kwargs)
                except Exception as exc:
                    last_exc = exc
                    if _is_quota_exhausted(exc):
                        _EXHAUSTED_MODELS.add(model_name)
            if round_idx < self._rounds - 1:
                await asyncio.sleep(self._backoff_sec * (round_idx + 1))
        assert last_exc is not None
        raise last_exc


class ResilientGeminiChatModel(BaseChatModel):
    """
    Стійка обгортка над ChatGoogleGenerativeAI із автоматичним fallback між моделями Gemini.
    Повністю підтримує invoke, ainvoke, bind_tools та with_structured_output.
    """

    model_names: list[str]
    api_key: str
    temperature: float | None = 0.0
    timeout_sec: float = 25.0
    fallback_rounds: int = 6
    _clients: list[tuple[str, ChatGoogleGenerativeAI]] = PrivateAttr(default_factory=list)

    def model_post_init(self, __context: Any) -> None:
        self._clients = [
            (name, _build_single_gemini_client(name, self.api_key, self.temperature, timeout_sec=self.timeout_sec))
            for name in self.model_names
        ]

    @property
    def _llm_type(self) -> str:
        return "resilient-google-gemini"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        last_exc: Exception | None = None
        for round_idx in range(self.fallback_rounds):
            for model_name, client in self._clients:
                if model_name in _EXHAUSTED_MODELS:
                    continue
                try:
                    return client._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                except Exception as exc:
                    last_exc = exc
                    if _is_quota_exhausted(exc):
                        _EXHAUSTED_MODELS.add(model_name)
            if round_idx < self.fallback_rounds - 1:
                time.sleep(2.0 * (round_idx + 1))
        assert last_exc is not None
        raise last_exc

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        last_exc: Exception | None = None
        for round_idx in range(self.fallback_rounds):
            for model_name, client in self._clients:
                if model_name in _EXHAUSTED_MODELS:
                    continue
                try:
                    return await client._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)
                except Exception as exc:
                    last_exc = exc
                    if _is_quota_exhausted(exc):
                        _EXHAUSTED_MODELS.add(model_name)
            if round_idx < self.fallback_rounds - 1:
                await asyncio.sleep(2.0 * (round_idx + 1))
        assert last_exc is not None
        raise last_exc

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[Any, Any]:
        bound = [(name, client.bind_tools(tools, **kwargs)) for name, client in self._clients]
        return _RetryFallbackRunnable(bound, rounds=self.fallback_rounds)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[Any, Any]:
        structured = [(name, client.with_structured_output(schema, **kwargs)) for name, client in self._clients]
        return _RetryFallbackRunnable(structured, rounds=self.fallback_rounds)


def get_llm(
    model: str | None = None,
    temperature: float = 0.0,
    enable_model_fallback: bool = True,
) -> BaseChatModel:
    """
    Створює та повертає стійкий екземпляр Google Gemini LLM з налаштуваннями із .env.
    """
    api_key = get_gemini_api_key()
    primary_model = get_gemini_model_name(model)
    if not enable_model_fallback:
        return _build_single_gemini_client(primary_model, api_key, temperature)

    ordered_models = [primary_model] + [m for m in DEFAULT_FALLBACK_MODELS if m != primary_model]
    return ResilientGeminiChatModel(
        model_names=ordered_models,
        api_key=api_key,
        temperature=temperature,
    )


def extract_text_content(content: Any) -> str:
    """
    Уніфіковано витягує текст із поля message.content.
    Нові версії langchain-google-genai іноді повертають список блоків [{'type': 'text', 'text': '...'}].
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p).strip()
    return str(content)
