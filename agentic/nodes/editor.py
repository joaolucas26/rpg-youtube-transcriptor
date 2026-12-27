from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agentic.llm import get_llm
from agentic.nodes.chronicler import _extract_text_content
from agentic.states import CampaignState
from utils.utils import _load_base_prompt

PROMPTS_YAML_PATH = str(Path(__file__).resolve().parent.parent / "prompts" / "prompts.yaml")


def _format_official_names(approved_entities: list[dict[str, Any]]) -> str:
    names = [
        str(ent.get("name") or ent.get("nome") or "").strip()
        for ent in (approved_entities or [])
    ]
    clean_names = [n for n in names if n]
    return ", ".join(clean_names) if clean_names else "(nenhum nome oficial extra informado)"


def editor(state: CampaignState) -> dict[str, Any]:
    """No LLM (Editor): gera o TL;DR (350-1400 chars) e reescreve quando recebe feedback do validator."""
    chronicle = (state.get("chronicle") or "").strip()
    if not chronicle:
        print("[editor] Cronica vazia. Pulando geracao do TL;DR.")
        return {"tldr_draft": "", "final_tldr": ""}

    retries = state.get("editor_retries") or 0
    previous_draft = (state.get("tldr_draft") or "").strip()
    feedback = (state.get("validation_feedback") or "").strip()
    official_names = _format_official_names(state.get("approved_entities") or [])

    system_prompt = _load_base_prompt(PROMPTS_YAML_PATH, prompt_key="editor")

    if retries > 0 and previous_draft and feedback:
        user_payload = (
            "Seu resumo anterior foi REPROVADO pelo Validador. Reescreva corrigindo exatamente a critica abaixo.\n\n"
            f"--- CRITICA DO VALIDADOR ---\n{feedback}\n\n"
            f"--- SEU RASCUNHO ANTERIOR ({len(previous_draft)} caracteres) ---\n{previous_draft}\n\n"
            f"--- NOMES OFICIAIS DO ELENCO/ENTIDADES ---\n{official_names}\n\n"
            f"--- CRONICA DETALHADA DE REFERENCIA ---\n{chronicle}"
        )
    else:
        user_payload = (
            f"--- NOMES OFICIAIS DO ELENCO/ENTIDADES ---\n{official_names}\n\n"
            f"--- CRONICA DETALHADA DA SESSAO ---\n{chronicle}"
        )

    attempt = retries + 1
    print(f"[editor] Gerando TL;DR (tentativa {attempt})...")

    response = get_llm("editor").invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_payload),
        ]
    )

    draft = _extract_text_content(response.content)
    print(f"[editor] Tentativa {attempt} concluida ({len(draft)} caracteres).")

    return {
        "tldr_draft": draft,
        "editor_retries": attempt,
    }
