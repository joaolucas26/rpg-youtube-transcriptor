import json
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agentic.llm import get_llm
from agentic.schemas import ReconcilerOutput
from agentic.states import CampaignState
from utils.utils import _load_base_prompt

PROMPTS_YAML_PATH = str(Path(__file__).resolve().parent.parent / "prompts" / "prompts.yaml")


def _build_reconciler_system_prompt(campaign_db: dict[str, Any]) -> str:
    off_game_terms = campaign_db.get("off_game_terms") or [
        "Foundry",
        "Discord",
        "microfone",
        "WhatsApp",
    ]
    off_game = ", ".join(str(t) for t in off_game_terms)

    return _load_base_prompt(
        PROMPTS_YAML_PATH,
        prompt_key="entity_reconciler",
        campaign_name=campaign_db.get("campaign_name", "Campanha de RPG"),
        system_name=campaign_db.get("system_name", "RPG de Mesa"),
        off_game=off_game,
    )


def entity_reconciler(state: CampaignState) -> dict[str, Any]:
    """No global (Reduce): reconcilia todas as candidatas com o banco oficial usando Structured Output."""
    candidates = state.get("candidate_entities") or []
    if not candidates:
        print("[entity_reconciler] Nenhuma candidata para reconciliar. Pulando chamada ao LLM.")
        return {"approved_entities": []}

    campaign_db = state.get("campaign_db") or {}
    official_entities = campaign_db.get("entities", {})

    system_prompt = _build_reconciler_system_prompt(campaign_db)
    user_payload = (
        "--- ENTIDADES OFICIAIS DA CAMPANHA ---\n"
        f"{json.dumps(official_entities, ensure_ascii=False, indent=2)}\n\n"
        f"--- CANDIDATAS EXTRAIDAS NESTA SESSAO ({len(candidates)}) ---\n"
        f"{json.dumps(candidates, ensure_ascii=False, indent=2)}"
    )

    print(
        f"[entity_reconciler] Reconciliando {len(candidates)} candidata(s) "
        f"contra o banco oficial..."
    )

    structured_llm = get_llm("entity_reconciler").with_structured_output(ReconcilerOutput)
    result: ReconcilerOutput = structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_payload),
        ]
    )

    approved = [ent.model_dump() for ent in result.approved_entities]
    print(
        f"[entity_reconciler] Aprovadas: {len(approved)} | Descartadas: {len(result.discarded)}"
    )
    for item in result.discarded:
        print(f"  [descartada] {item.name}: {item.reason}")

    return {"approved_entities": approved}
