from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agentic.config import MAX_EDITOR_RETRIES
from agentic.llm import get_llm
from agentic.schemas import ValidatorOutput
from agentic.states import CampaignState
from utils.utils import _load_base_prompt

PROMPTS_YAML_PATH = str(Path(__file__).resolve().parent.parent / "prompts" / "prompts.yaml")
TLDR_MIN_CHARS = 350
TLDR_MAX_CHARS = 1400


def validator(state: CampaignState) -> dict[str, Any]:
    """No hibrido (Validador): checa tamanho deterministicamente e depois valida fidelidade via LLM."""
    draft = (state.get("tldr_draft") or "").strip()
    chronicle = (state.get("chronicle") or "").strip()

    if not draft:
        print("[validator] Rascunho vazio — nada a validar.")
        return {
            "is_tldr_valid": True,
            "validation_feedback": "OK",
            "final_tldr": "",
        }

    # 1. Validacao deterministica de tamanho (0 tokens gastos)
    length = len(draft)
    if length < TLDR_MIN_CHARS:
        feedback = (
            f"O resumo esta curto demais ({length} caracteres). "
            f"Expanda para ficar entre {TLDR_MIN_CHARS} e {TLDR_MAX_CHARS} caracteres, "
            "cobrindo inicio, desenvolvimento e desfecho sem inventar fatos."
        )
        print(f"[validator] REPROVADO (deterministico): {feedback}")
        return {"is_tldr_valid": False, "validation_feedback": feedback}

    if length > TLDR_MAX_CHARS:
        excess = length - TLDR_MAX_CHARS
        feedback = (
            f"O resumo esta longo demais ({length} caracteres; excede o limite em {excess} chars). "
            f"Enxugue para ficar entre {TLDR_MIN_CHARS} e {TLDR_MAX_CHARS} caracteres mantendo o arco completo."
        )
        print(f"[validator] REPROVADO (deterministico): {feedback}")
        return {"is_tldr_valid": False, "validation_feedback": feedback}

    # 2. Validacao semantica via Gemini com Structured Output
    system_prompt = _load_base_prompt(PROMPTS_YAML_PATH, prompt_key="validator")
    user_payload = (
        f"--- CRONICA DETALHADA ---\n{chronicle}\n\n"
        f"--- RESUMO EXECUTIVO (TL;DR - {length} caracteres) ---\n{draft}"
    )

    structured_llm = get_llm("validator").with_structured_output(ValidatorOutput)
    result: ValidatorOutput = structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_payload),
        ]
    )

    if result.approved:
        print(f"[validator] APROVADO ({length} caracteres).")
        return {
            "is_tldr_valid": True,
            "validation_feedback": result.feedback or "OK",
            "final_tldr": draft,
        }

    print(f"[validator] REPROVADO (LLM): {result.feedback}")
    return {
        "is_tldr_valid": False,
        "validation_feedback": result.feedback,
    }


def route_after_validation(state: CampaignState) -> str:
    """Aresta condicional do loop de reflexao: volta para o editor ou segue para save_outputs."""
    if state.get("is_tldr_valid"):
        return "save_outputs"

    retries = state.get("editor_retries") or 0
    if retries >= MAX_EDITOR_RETRIES:
        print(
            f"[validator] Limite de {MAX_EDITOR_RETRIES} tentativas atingido. "
            "Seguindo com o ultimo rascunho."
        )
        return "save_outputs"

    return "editor"
