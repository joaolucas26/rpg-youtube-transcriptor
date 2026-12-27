from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agentic.llm import get_llm
from agentic.nodes.chronicler import _format_cast
from agentic.schemas import HighlightDetectorOutput
from agentic.states import CampaignState
from utils.utils import _load_base_prompt

PROMPTS_YAML_PATH = str(Path(__file__).resolve().parent.parent / "prompts" / "prompts.yaml")


def _list_wiki_entity_names(campaign_db: dict[str, Any]) -> str:
    raw = campaign_db.get("entities") or {}
    names: list[str] = []
    if isinstance(raw, dict):
        for key, card in raw.items():
            if isinstance(card, dict):
                names.append(str(card.get("name") or card.get("nome") or key))
            else:
                names.append(str(key))
    elif isinstance(raw, list):
        for card in raw:
            if isinstance(card, dict):
                n = card.get("name") or card.get("nome")
                if n:
                    names.append(str(n))
    return ", ".join(sorted(set(names))) if names else "(nenhuma entidade cadastrada)"


def highlight_detector(state: CampaignState) -> dict[str, Any]:
    """No LLM: detecta os 3 momentos mais memoraveis da sessao protagonizados pelos PJs."""
    chronicle = (state.get("chronicle") or "").strip()
    if not chronicle:
        print("[highlight_detector] Cronica vazia. Pulando deteccao de highlights.")
        return {"highlights": []}

    active_db = state.get("updated_campaign_db") or state.get("campaign_db") or {}
    system_prompt = _load_base_prompt(
        PROMPTS_YAML_PATH,
        prompt_key="highlight_detector",
        campaign_name=active_db.get("campaign_name")
        or state.get("campaign_name", "Campanha de RPG"),
        system_name=active_db.get("system_name", "RPG de Mesa"),
    )

    cast_block = _format_cast(active_db)
    wiki_names = _list_wiki_entity_names(active_db)

    user_payload = (
        "--- ELENCO OFICIAL DE PJs (TODOS OS HIGHLIGHTS DEVEM FOCAR NESTES PERSONAGENS) ---\n"
        f"{cast_block}\n\n"
        "--- ENTIDADES OFICIAIS NA WIKI (USE ESTES NOMES EXATOS EM involved_entities) ---\n"
        f"{wiki_names}\n\n"
        f"--- CRONICA DETALHADA DA SESSAO '{state.get('session_id', 'sessao')}' ---\n"
        f"{chronicle}"
    )

    print("[highlight_detector] Detectando os 3 momentos mais memoraveis da sessao...")

    structured_llm = get_llm("highlight_detector").with_structured_output(
        HighlightDetectorOutput
    )
    result: HighlightDetectorOutput = structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_payload),
        ]
    )

    highlights = [item.model_dump() for item in result.highlights]
    print(f"[highlight_detector] {len(highlights)} highlight(s) detectado(s):")
    for idx, hl in enumerate(highlights, start=1):
        print(
            f"  {idx}. [{hl['emotion']}] {hl['title']} "
            f"(PJs={hl['featured_pcs']} | entidades={hl['involved_entities']})"
        )

    return {"highlights": highlights}
