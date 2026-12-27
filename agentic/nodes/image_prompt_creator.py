import json
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agentic.llm import get_llm
from agentic.schemas import ImagePromptCreatorOutput
from agentic.states import CampaignState
from agentic.tools import _normalize
from utils.utils import _load_base_prompt

PROMPTS_YAML_PATH = str(Path(__file__).resolve().parent.parent / "prompts" / "prompts.yaml")


def _lookup_visual_descriptions(
    highlights: list[dict[str, Any]],
    campaign_db: dict[str, Any],
) -> dict[str, dict[str, str]]:
    """Busca deterministicamente apenas as fichas visuais das entidades citadas nos highlights."""
    wanted_terms: set[str] = set()
    for hl in highlights:
        for name in (hl.get("featured_pcs") or []) + (hl.get("involved_entities") or []):
            norm = _normalize(str(name))
            if norm:
                wanted_terms.add(norm)

    entities = campaign_db.get("entities") or {}
    visual_cards: dict[str, dict[str, str]] = {}

    if isinstance(entities, dict):
        items = list(entities.items())
    elif isinstance(entities, list):
        items = [
            (str(c.get("name") or c.get("nome") or ""), c)
            for c in entities
            if isinstance(c, dict)
        ]
    else:
        items = []

    for key, card in items:
        if not isinstance(card, dict):
            continue
        card_name = str(card.get("name") or card.get("nome") or key).strip()
        aliases = [str(a) for a in (card.get("aliases") or card.get("apelidos") or [])]
        card_terms = {_normalize(t) for t in [key, card_name, *aliases] if t}

        if card_terms & wanted_terms:
            visual_cards[card_name] = {
                "type": str(card.get("type") or card.get("tipo") or ""),
                "visual_description": str(card.get("visual_description") or "").strip(),
                "description": str(
                    card.get("description") or card.get("descricao") or ""
                ).strip(),
            }

    return visual_cards


def image_prompt_creator(state: CampaignState) -> dict[str, Any]:
    """No LLM: gera prompts detalhados de ilustracao (rascunho a lapis com rasuras) para cada highlight."""
    highlights = state.get("highlights") or []
    if not highlights:
        print("[image_prompt_creator] Nenhum highlight disponivel. Pulando criacao de prompts.")
        return {"image_prompts": []}

    active_db = state.get("updated_campaign_db") or state.get("campaign_db") or {}
    visual_cards = _lookup_visual_descriptions(highlights, active_db)

    system_prompt = _load_base_prompt(
        PROMPTS_YAML_PATH,
        prompt_key="image_prompt_creator",
        campaign_name=active_db.get("campaign_name")
        or state.get("campaign_name", "Campanha de RPG"),
        system_name=active_db.get("system_name", "RPG de Mesa"),
    )

    user_payload = (
        f"--- DESCRICOES VISUAIS DO BANCO DA CAMPANHA ({len(visual_cards)} ficha(s) relevante(s)) ---\n"
        f"{json.dumps(visual_cards, ensure_ascii=False, indent=2)}\n\n"
        f"--- HIGHLIGHTS DA SESSAO '{state.get('session_id', 'sessao')}' ({len(highlights)}) ---\n"
        f"{json.dumps(highlights, ensure_ascii=False, indent=2)}"
    )

    print(
        f"[image_prompt_creator] Criando prompts de rascunho a lapis para {len(highlights)} highlight(s) "
        f"(usando {len(visual_cards)} ficha(s) visual(is) do DB)..."
    )

    structured_llm = get_llm("image_prompt_creator").with_structured_output(
        ImagePromptCreatorOutput
    )
    result: ImagePromptCreatorOutput = structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_payload),
        ]
    )

    prompts = [p.model_dump() for p in result.prompts]
    print(f"[image_prompt_creator] {len(prompts)} prompt(s) de imagem gerado(s).")
    for idx, p in enumerate(prompts, start=1):
        print(
            f"  {idx}. {p['highlight_title']} [{p['emotion']} | {p['composition_shot']}] "
            f"({len(p['prompt_en'])} chars)"
        )

    return {"image_prompts": prompts}
