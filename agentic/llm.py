import os
from typing import Any

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from agentic.config import get_model_config
from agentic.cost_tracker import cost_tracker

load_dotenv()

FIXED_SAMPLING_PREFIXES = ("gemini-3.5-", "gemini-3.6-", "gemini-3.8-", "gemini-4-")


def _get_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "Chave da API nao encontrada. Defina GEMINI_API_KEY no arquivo .env."
        )
    return api_key


def get_llm(
    agent_name: str,
    *,
    temperature: float | None = None,
    thinking_level: str | None = None,
    profile: str | None = None,
) -> ChatGoogleGenerativeAI:
    """Fabrica central de clientes Gemini configurados por agente e perfil (dev/prod)."""
    model_name, default_temp, default_thinking = get_model_config(
        agent_name, profile=profile
    )
    final_temp = default_temp if temperature is None else temperature
    final_thinking = default_thinking if thinking_level is None else thinking_level

    kwargs: dict[str, Any] = {
        "model": model_name,
        "google_api_key": _get_api_key(),
        "callbacks": [cost_tracker.make_callback(agent_name, model_name)],
    }

    if not model_name.startswith(FIXED_SAMPLING_PREFIXES):
        kwargs["temperature"] = final_temp

    if final_thinking:
        kwargs["thinking_config"] = {"thinking_level": final_thinking}

    return ChatGoogleGenerativeAI(**kwargs)
