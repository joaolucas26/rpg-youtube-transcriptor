import os
from datetime import timedelta
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CHRONICLER_PROMPT = (
    "Você é um cronista especialista em RPG de mesa. Resuma detalhadamente todas as cenas "
    "em tópicos cronológicos (## Título da Fase/Cena, sem timestamps), preservando cartas/inscrições "
    "literalmente e filtrando conversas off-game. Responda em PT-BR."
)


def _apply_template_vars(template: str, variables: dict[str, Any]) -> str:
    """Substitui apenas placeholders explicitos ({chave}) sem quebrar JSON literal no prompt."""
    rendered = template
    for key, value in variables.items():
        rendered = rendered.replace(f"{{{key}}}", str(value))
    return rendered


def _load_base_prompt(
    prompt_path: str,
    prompt_key: str | None = None,
    **variables: Any,
) -> str:
    """Carrega um prompt a partir de um arquivo .yaml/.yml (por chave) ou .txt."""
    if not prompt_path or not os.path.exists(prompt_path):
        return _apply_template_vars(DEFAULT_CHRONICLER_PROMPT, variables)

    suffix = Path(prompt_path).suffix.lower()
    with open(prompt_path, "r", encoding="utf-8") as f:
        if suffix in (".yaml", ".yml"):
            data = yaml.safe_load(f) or {}
            if not isinstance(data, dict):
                raise ValueError(f"YAML invalido em '{prompt_path}': esperado um mapeamento de chaves.")
            if not prompt_key:
                raise ValueError(
                    f"Informe 'prompt_key' ao ler prompts em YAML (chaves disponiveis: {list(data.keys())})."
                )
            if prompt_key not in data:
                raise KeyError(
                    f"Chave '{prompt_key}' nao encontrada em '{prompt_path}'. Disponiveis: {list(data.keys())}"
                )
            entry = data[prompt_key]
            raw_prompt = entry.get("system", "") if isinstance(entry, dict) else str(entry)
            return _apply_template_vars(raw_prompt.strip(), variables)

        raw_prompt = f.read().strip()
        return _apply_template_vars(raw_prompt, variables)


def format_timestamp(seconds):
    """Formats seconds into HH:MM:SS,ms format."""
    delta = timedelta(seconds=seconds)
    hours, remainder = divmod(delta.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    milliseconds = delta.microseconds // 1000
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"


def timestamp_to_seconds(ts_str):
    """Converts HH:MM:SS,ms string back to total seconds."""
    try:
        h, m, s_ms = ts_str.split(":")
        s, ms = s_ms.split(",")
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0
    except (ValueError, AttributeError):
        return 0.0
