import os
from typing import Literal

ProfileName = Literal["dev", "prod"]

DEFAULT_PROFILE: ProfileName = "dev"

MODEL_PROFILES: dict[str, dict[str, str]] = {
    "dev": {
        "entity_extractor": "gemini-3.5-flash-lite",
        "entity_reconciler": "gemini-3.5-flash-lite",
        "chronicler": "gemini-3.5-flash-lite",
        "librarian": "gemini-3.5-flash-lite",
        "editor": "gemini-3.5-flash-lite",
        "validator": "gemini-3.5-flash-lite",
    },
    "prod": {
        "entity_extractor": "gemini-3.8-flash",
        "entity_reconciler": "gemini-3.8-flash",
        "chronicler": "gemini-4-hydrogen",
        "librarian": "gemini-4-hydrogen",
        "editor": "gemini-3.8-flash",
        "validator": "gemini-3.5-flash-lite",
    },
}

DEFAULT_TEMPERATURES: dict[str, float] = {
    "entity_extractor": 0.0,
    "entity_reconciler": 0.0,
    "chronicler": 0.3,
    "librarian": 0.0,
    "editor": 0.3,
    "validator": 0.0,
}

# Limites operacionais do grafo
MAX_CONCURRENCY = 5
MAX_EDITOR_RETRIES = 3


def get_model_config(agent_name: str, profile: str | None = None) -> tuple[str, float]:
    """Retorna (model_name, temperature) configurados para o agente informado."""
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
    return model_name, temperature
