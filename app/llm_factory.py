"""Create the chat model for a provider: ollama | gemini | openai."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import httpx
from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from app.config import LLMProvider, Settings

logger = logging.getLogger(__name__)

OLLAMA_CHECK_TIMEOUT_SECONDS = 3.0
MODEL_FIELD = {"ollama": "ollama_model", "gemini": "gemini_model", "openai": "openai_model"}
PROVIDER_NAMES = {"ollama": "Ollama", "gemini": "Gemini", "openai": "OpenAI"}
PROVIDER_NOTES = {"ollama": "local, free", "gemini": "Google API", "openai": "OpenAI API, paid"}


class LLMUnavailableError(RuntimeError):
    """The LLM cannot be used. The message tells the user how to fix it."""


@dataclass(frozen=True)
class LLMOption:
    """One selectable LLM: a provider plus a model name."""

    provider: LLMProvider
    model: str

    @property
    def label(self) -> str:
        """e.g. 'Ollama · qwen2.5:3b (local, free)'."""
        return f"{PROVIDER_NAMES[self.provider]} · {self.model} ({PROVIDER_NOTES[self.provider]})"


def configured_option(settings: Settings) -> LLMOption:
    """The LLM chosen in `.env`."""
    return LLMOption(settings.llm_provider, getattr(settings, MODEL_FIELD[settings.llm_provider]))


def settings_for(settings: Settings, option: LLMOption) -> Settings:
    """A copy of `settings` that uses `option` as the LLM."""
    return settings.model_copy(update={"llm_provider": option.provider, MODEL_FIELD[option.provider]: option.model})


def available_llm_options(settings: Settings) -> list[LLMOption]:
    """LLMs the user can pick right now, with the configured one first."""
    options = [LLMOption("ollama", name) for name in list_ollama_chat_models(settings)]
    if _has_key(settings.google_api_key):
        options.append(LLMOption("gemini", settings.gemini_model))
    if _has_key(settings.openai_api_key):
        options.append(LLMOption("openai", settings.openai_model))
    default = configured_option(settings)
    return [default] + [option for option in options if option != default]


def list_ollama_chat_models(settings: Settings) -> list[str]:
    """Names of the chat models pulled in Ollama; empty if Ollama is not reachable."""
    try:
        models = _fetch_ollama_models(settings)
    except httpx.HTTPError:
        return []
    return sorted(
        model["name"]
        for model in models
        if "embed" not in model.get("name", "") and "bert" not in model.get("details", {}).get("family", "")
    )


def check_llm_ready(settings: Settings) -> None:
    """Raise LLMUnavailableError with a friendly message if the LLM can't be used."""
    provider = settings.llm_provider
    if provider == "ollama":
        _check_ollama(settings)
    elif provider == "gemini" and not _has_key(settings.google_api_key):
        raise LLMUnavailableError(
            "Gemini needs GOOGLE_API_KEY. Add a free key from https://aistudio.google.com/apikey "
            "to your .env file, or choose an Ollama model."
        )
    elif provider == "openai" and not _has_key(settings.openai_api_key):
        raise LLMUnavailableError(
            "OpenAI needs OPENAI_API_KEY in your .env file. Or choose an Ollama model, which is free."
        )


def get_chat_model(settings: Settings) -> BaseChatModel:
    """Return a LangChain chat model for `settings.llm_provider`."""
    provider = settings.llm_provider
    logger.info("Using LLM %s", describe_llm(settings))

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=settings.llm_temperature,
            num_predict=settings.llm_max_tokens,
            num_ctx=settings.ollama_num_ctx,
            keep_alive=settings.ollama_keep_alive,
            client_kwargs={"timeout": settings.llm_timeout_seconds},
        )

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=settings.llm_temperature,
            max_output_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
        )

    raise LLMUnavailableError(f"Unknown LLM_PROVIDER '{provider}'. Use ollama, gemini or openai.")


def describe_llm(settings: Settings) -> str:
    """Short label, e.g. 'ollama / qwen2.5:3b'."""
    option = configured_option(settings)
    return f"{option.provider} / {option.model}"


def warm_up(settings: Settings) -> None:
    """Load the Ollama model into memory now, so the first question doesn't wait for it."""
    if settings.llm_provider != "ollama":
        return
    url = settings.ollama_base_url.rstrip("/")
    started = time.perf_counter()
    try:
        httpx.post(
            f"{url}/api/generate",
            json={"model": settings.ollama_model, "keep_alive": settings.ollama_keep_alive},
            timeout=settings.llm_timeout_seconds,
        ).raise_for_status()
        logger.info("Warmed up %s in %.1fs", settings.ollama_model, time.perf_counter() - started)
    except httpx.HTTPError as exc:
        logger.warning("Could not warm up %s: %s", settings.ollama_model, exc)


def _has_key(secret: SecretStr | None) -> bool:
    return bool(secret and secret.get_secret_value().strip())


def _fetch_ollama_models(settings: Settings) -> list[dict]:
    url = settings.ollama_base_url.rstrip("/")
    response = httpx.get(f"{url}/api/tags", timeout=OLLAMA_CHECK_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json().get("models", [])


def _check_ollama(settings: Settings) -> None:
    url = settings.ollama_base_url.rstrip("/")
    try:
        models = _fetch_ollama_models(settings)
    except httpx.HTTPError as exc:
        raise LLMUnavailableError(
            f"Cannot reach Ollama at {url}. Start it with `ollama serve` (or open the Ollama app), "
            "or choose Gemini/OpenAI if you have a key."
        ) from exc

    pulled = {model.get("name", "") for model in models}
    wanted = settings.ollama_model
    if wanted not in pulled and f"{wanted}:latest" not in pulled:
        raise LLMUnavailableError(
            f"The Ollama model '{wanted}' is not downloaded. Run `ollama pull {wanted}` "
            f"(available: {', '.join(sorted(pulled)) or 'none'})."
        )
