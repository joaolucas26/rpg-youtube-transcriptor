import os
from typing import Literal

ProfileName = Literal["dev", "prod"]

DEFAULT_PROFILE: ProfileName = "dev"

MODEL_PROFILES: dict[str, dict[str, str]] = {
    "dev": {
        "entity_extractor": "gemini-3.8-flash",
        "entity_reconciler": "gemini-3.5-flash-lite",
        "chronicler": "gemini-3.5-flash-lite",
        "librarian": "gemini-3.5-flash-lite",
        "editor": "gemini-3.5-flash-lite",
        "validator": "gemini-3.5-flash-lite",
        "highlight_detector": "gemini-3.5-flash-lite",
        "image_prompt_creator": "gemini-3.5-flash-lite",
    },
    "prod": {
        "entity_extractor": "gemini-3.8-flash",
        "entity_reconciler": "gemini-3.8-flash",
        "chronicler": "gemini-4-hydrogen",
        "librarian": "gemini-4-hydrogen",
        "editor": "gemini-3.8-flash",
        "validator": "gemini-3.5-flash-lite",
        "highlight_detector": "gemini-3.8-flash",
        "image_prompt_creator": "gemini-3.8-flash",
    },
}

DEFAULT_TEMPERATURES: dict[str, float] = {
    "entity_extractor": 0.0,
    "entity_reconciler": 0.0,
    "chronicler": 0.3,
    "librarian": 0.0,
    "editor": 0.3,
    "validator": 0.0,
    "highlight_detector": 0.3,
    "image_prompt_creator": 0.4,
}

# Esforco de raciocinio (thinking_level) por agente: reduz thinking tokens onde nao e necessario
DEFAULT_THINKING_LEVELS: dict[str, str] = {
    "entity_extractor": "low",
    "entity_reconciler": "low",
    "chronicler": "medium",
    "librarian": "low",
    "editor": "low",
    "validator": "low",
    "highlight_detector": "low",
    "image_prompt_creator": "low",
}

# Preco estimado por 1M de tokens (entrada, saida) em USD na Gemini API
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),  # Promo ate 31/12/2026; apos: (1.50, 7.50)
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-carbon": (2.00, 10.00),
    "gemini-4-neon": (3.00, 15.00),
}

# Limites operacionais do grafo
MAX_CONCURRENCY = 3
MAX_EDITOR_RETRIES = 3


def estimate_cost_usd(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """Calcula o custo estimado em USD para um modelo com base nos tokens consumidos."""
    input_rate, output_rate = MODEL_PRICING_USD_PER_1M.get(model_name, (0.0, 0.0))
    return (input_tokens / 1_000_000) * input_rate + (
        output_tokens / 1_000_000
    ) * output_rate


def get_model_config(agent_name: str, profile: str | None = None) -> tuple[str, float, str]:
    """Retorna (model_name, temperature, thinking_level) configurados para o agente informado."""
    active_profile = os.getenv("AGENTIC_PROFILE", DEFAULT_PROFILE)
    selected_profile = (profile or active_profile).strip().lower()
    if selected_profile not in MODEL_PROFILES:
        valid = ", ".join(MODEL_PROFILES.keys())
        raise ValueError(
            f"Perfil invalido '{selected_profile}'. Use um destes: {valid}."
        )

    profile_models = MODEL_PROFILES[selected_profile]
    if agent_name not in profile_models:
        valid_agents = ", ".join(profile_models.keys())
        raise ValueError(
            f"Agente desconhecido '{agent_name}'. Agentes configurados: {valid_agents}."
        )

    model_name = profile_models[agent_name]
    temperature = DEFAULT_TEMPERATURES.get(agent_name, 0.0)
    thinking_level = DEFAULT_THINKING_LEVELS.get(agent_name, "low")
    return model_name, temperature, thinking_level
