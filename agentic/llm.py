import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from agentic.config import get_model_config

load_dotenv()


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
    profile: str | None = None,
) -> ChatGoogleGenerativeAI:
    """Fabrica central de clientes Gemini configurados por agente e perfil (dev/prod)."""
    model_name, default_temp = get_model_config(agent_name, profile=profile)
    final_temp = default_temp if temperature is None else temperature

    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=final_temp,
        google_api_key=_get_api_key(),
    )
