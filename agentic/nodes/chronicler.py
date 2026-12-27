from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agentic.llm import get_llm
from agentic.states import CampaignState
from utils.utils import _load_base_prompt


def _extract_text_content(content: Any) -> str:
    """Extrai texto limpo de AIMessage.content (suporta str pura ou lista de blocos)."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


def _format_glossary(approved_entities: list[dict[str, Any]]) -> str:
    """Formata o glossario oficial de entidades normalizadas para guiar a grafia da cronica."""
    if not approved_entities:
        return "(nenhuma entidade normalizada disponivel)"

    lines: list[str] = []
    for ent in approved_entities:
        name = ent.get("name") or ent.get("nome") or "Desconhecido"
        ent_type = ent.get("type") or ent.get("tipo") or "desconhecido"
        desc = ent.get("description") or ent.get("descricao") or ""
        aliases = ent.get("aliases") or ent.get("apelidos") or []
        alias_str = f" | aliases/erros foneticos: {', '.join(aliases)}" if aliases else ""
        lines.append(f"- **{name}** ({ent_type}): {desc}{alias_str}")
    return "\n".join(lines)


def _format_transcript_blocks(chunks: list[str]) -> str:
    """Organiza os chunks em blocos cronologicos numerados."""
    return "\n\n".join(
        f"=== BLOCO {idx} ===\n{chunk}" for idx, chunk in enumerate(chunks, start=1)
    )


def _load_chronicler_prompt(prompt_path: str) -> str:
    suffix = Path(prompt_path).suffix.lower() if prompt_path else ""
    if suffix in (".yaml", ".yml"):
        return _load_base_prompt(prompt_path, prompt_key="chronicler")
    return _load_base_prompt(prompt_path)


def _format_cast(campaign_db: dict[str, Any]) -> str:
    cast = campaign_db.get("cast") or campaign_db.get("players") or []
    if isinstance(cast, dict):
        return "\n".join(f"- {k}: {v}" for k, v in cast.items()) or "(nao informado)"
    if isinstance(cast, list) and cast:
        return "\n".join(f"- {item}" for item in cast)
    return "(nao informado)"


def chronicler(state: CampaignState) -> dict[str, Any]:
    """No LLM (Cronista): escreve a cronica detalhada em fases cronologicas usando entidades normalizadas."""
    chunks = state.get("chunks") or []
    if not chunks:
        print("[chronicler] Nenhum chunk disponivel. Pulando geracao da cronica.")
        return {"chronicle": ""}

    campaign_db = state.get("campaign_db") or {}
    system_prompt = _load_chronicler_prompt(state.get("prompt_path", ""))
    cast_block = _format_cast(campaign_db)
    glossary_block = _format_glossary(state.get("approved_entities") or [])
    transcript_block = _format_transcript_blocks(chunks)

    user_payload = (
        f"Campanha: {campaign_db.get('campaign_name') or state.get('campaign_name', 'Campanha de RPG')} "
        f"({campaign_db.get('system_name', 'RPG de Mesa')}) | "
        f"Sessao: {state.get('session_id', 'sessao')}\n\n"
        "--- ELENCO OFICIAL DA MESA (USE SEMPRE ESTAS GRAFIAS PARA OS PJs) ---\n"
        f"{cast_block}\n\n"
        "--- GLOSSARIO OFICIAL DE ENTIDADES NORMALIZADAS ---\n"
        "Use SEMPRE o nome oficial abaixo ao mencionar estas entidades, mesmo quando "
        "a transcricao contiver um de seus aliases ou deformacoes foneticas:\n"
        f"{glossary_block}\n\n"
        "--- TRANSCRICAO LIMPA EM BLOCOS CRONOLOGICOS ---\n"
        "(Nota: blocos consecutivos podem repetir 2 a 3 falas na borda para preservar "
        "contexto; nao duplique cenas por causa disso.)\n\n"
        f"{transcript_block}"
    )

    print(
        f"[chronicler] Gerando cronica detalhada a partir de {len(chunks)} bloco(s) "
        f"({len(transcript_block)} chars)..."
    )

    response = get_llm("chronicler").invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_payload),
        ]
    )

    chronicle_text = _extract_text_content(response.content)
    scene_count = sum(
        1 for line in chronicle_text.splitlines() if line.strip().startswith("## ")
    )
    print(
        f"[chronicler] Cronica gerada: {len(chronicle_text)} chars | {scene_count} fase(s) (##)."
    )

    return {"chronicle": chronicle_text}
