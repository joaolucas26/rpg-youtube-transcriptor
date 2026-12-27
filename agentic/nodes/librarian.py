import copy
import json
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agentic.llm import get_llm
from agentic.schemas import EntityRelationship, LibrarianOutput, WikiEntityUpdate
from agentic.states import CampaignState
from utils.utils import _load_base_prompt

PROMPTS_YAML_PATH = str(Path(__file__).resolve().parent.parent / "prompts" / "prompts.yaml")


def _build_librarian_system_prompt(campaign_db: dict[str, Any], session_id: str) -> str:
    return _load_base_prompt(
        PROMPTS_YAML_PATH,
        prompt_key="librarian",
        campaign_name=campaign_db.get("campaign_name", "Campanha de RPG"),
        system_name=campaign_db.get("system_name", "RPG de Mesa"),
        session_id=session_id,
    )


def _normalize_entities_dict(campaign_db: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = campaign_db.get("entities")
    if isinstance(raw, dict):
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
    if isinstance(raw, list):
        normalized: dict[str, dict[str, Any]] = {}
        for item in raw:
            if isinstance(item, dict):
                name = str(item.get("name") or item.get("nome") or "").strip()
                if name:
                    normalized[name] = dict(item)
        return normalized
    return {}


def _merge_relationships(
    existing: list[dict[str, Any]],
    incoming: list[EntityRelationship],
) -> list[dict[str, str]]:
    by_target: dict[str, dict[str, str]] = {}
    for rel in existing or []:
        if isinstance(rel, dict) and rel.get("target"):
            target = str(rel["target"]).strip()
            by_target[target.lower()] = {
                "target": target,
                "relation": str(rel.get("relation", "")).strip(),
            }

    for rel in incoming or []:
        target = rel.target.strip()
        if target:
            by_target[target.lower()] = {
                "target": target,
                "relation": rel.relation.strip(),
            }
    return list(by_target.values())


def _upsert_session_history(
    history: list[dict[str, Any]],
    session_id: str,
    summary: str,
    change: str,
) -> list[dict[str, str]]:
    """Registra a entrada da sessao de forma idempotente (atualiza se session_id ja existir)."""
    entry = {
        "session_id": session_id,
        "summary": summary.strip(),
        "change": change.strip(),
    }
    updated_history = [dict(item) for item in (history or []) if isinstance(item, dict)]
    for i, item in enumerate(updated_history):
        if item.get("session_id") == session_id:
            updated_history[i] = entry
            return updated_history
    updated_history.append(entry)
    return updated_history


def _merge_aliases(name: str, *alias_groups: list[str]) -> list[str]:
    seen = {name.strip().lower()}
    merged: list[str] = []
    for group in alias_groups:
        for alias in group or []:
            clean = str(alias).strip()
            key = clean.lower()
            if clean and key not in seen:
                seen.add(key)
                merged.append(clean)
    return merged


def _apply_wiki_updates(
    campaign_db: dict[str, Any],
    updates: list[WikiEntityUpdate],
    session_id: str,
    approved_entities: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Aplica os deltas da sessao numa copia profunda do campaign_db (merge deterministico)."""
    updated_db = copy.deepcopy(campaign_db or {})
    entities = _normalize_entities_dict(updated_db)

    aliases_by_approved: dict[str, list[str]] = {}
    for ent in approved_entities or []:
        ent_name = str(ent.get("name") or ent.get("nome") or "").strip().lower()
        if ent_name:
            aliases_by_approved[ent_name] = list(
                ent.get("aliases") or ent.get("apelidos") or []
            )

    stats = {"created": 0, "updated": 0, "renamed": 0}

    for upd in updates:
        target_name = upd.name.strip()
        if not target_name:
            continue

        replaces = upd.replaces_name.strip()
        old_card: dict[str, Any] = {}

        if replaces and replaces != target_name and replaces in entities:
            old_card = entities.pop(replaces)
            stats["renamed"] += 1

        existing_card = entities.get(target_name) or old_card
        is_new = not bool(existing_card)

        old_aliases = list(existing_card.get("aliases") or [])
        extra_replace = [replaces] if replaces and replaces != target_name else []
        reconciler_aliases = aliases_by_approved.get(target_name.lower(), [])

        prev_visual = str(existing_card.get("visual_description") or "").strip()
        final_visual = upd.visual_description.strip() or prev_visual

        merged_card = {
            "name": target_name,
            "type": upd.type,
            "status": upd.status.strip() or existing_card.get("status", "ativo"),
            "description": upd.new_description.strip(),
            "visual_description": final_visual,
            "aliases": _merge_aliases(
                target_name, old_aliases, extra_replace, reconciler_aliases
            ),
            "relationships": _merge_relationships(
                existing_card.get("relationships") or [],
                upd.relationships,
            ),
            "updates": _upsert_session_history(
                existing_card.get("updates") or [],
                session_id=session_id,
                summary=upd.summary,
                change=upd.change,
            ),
        }

        entities[target_name] = merged_card
        if is_new:
            stats["created"] += 1
        elif not replaces:
            stats["updated"] += 1

    updated_db["entities"] = entities
    return updated_db, stats


def _filter_relevant_entities(
    current_entities: dict[str, dict[str, Any]],
    chronicle: str,
    approved_entities: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Envia ao LLM apenas fichas existentes mencionadas na cronica ou nas entidades aprovadas."""
    if not current_entities:
        return {}

    chronicle_lower = chronicle.lower()
    approved_terms: set[str] = set()
    for ent in approved_entities or []:
        name = str(ent.get("name") or ent.get("nome") or "").strip().lower()
        if name:
            approved_terms.add(name)
        for alias in ent.get("aliases") or ent.get("apelidos") or []:
            a = str(alias).strip().lower()
            if a:
                approved_terms.add(a)

    relevant: dict[str, dict[str, Any]] = {}
    for key, card in current_entities.items():
        terms = [key.lower(), str(card.get("name", "")).strip().lower()]
        terms.extend(str(a).strip().lower() for a in (card.get("aliases") or []))
        if any(t and (t in chronicle_lower or t in approved_terms) for t in terms):
            relevant[key] = card

    return relevant


def librarian(state: CampaignState) -> dict[str, Any]:
    """No LLM (Bibliotecario / Wiki): gera deltas da sessao e atualiza o banco oficial em memoria."""
    chronicle = (state.get("chronicle") or "").strip()
    if not chronicle:
        print("[librarian] Cronica vazia. Pulando atualizacao da wiki.")
        return {}

    campaign_db = state.get("campaign_db") or {}
    session_id = state.get("session_id", "sessao")
    approved_entities = state.get("approved_entities") or []

    system_prompt = _build_librarian_system_prompt(campaign_db, session_id)
    all_entities = _normalize_entities_dict(campaign_db)
    relevant_entities = _filter_relevant_entities(
        all_entities, chronicle, approved_entities
    )

    user_payload = (
        "--- FICHAS ATUAIS RELEVANTES DO BANCO DA CAMPANHA ---\n"
        f"{json.dumps(relevant_entities, ensure_ascii=False, indent=2)}\n\n"
        "--- ENTIDADES NORMALIZADAS NESTA SESSAO ---\n"
        f"{json.dumps(approved_entities, ensure_ascii=False, indent=2)}\n\n"
        f"--- CRONICA DETALHADA DA SESSAO '{session_id}' ---\n"
        f"{chronicle}"
    )

    print(
        f"[librarian] Atualizando wiki da sessao '{session_id}' "
        f"({len(relevant_entities)}/{len(all_entities)} ficha(s) relevante(s) enviada(s) ao LLM)..."
    )

    structured_llm = get_llm("librarian").with_structured_output(LibrarianOutput)
    result: LibrarianOutput = structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_payload),
        ]
    )

    updated_db, stats = _apply_wiki_updates(
        campaign_db=campaign_db,
        updates=result.updates,
        session_id=session_id,
        approved_entities=approved_entities,
    )

    print(
        f"[librarian] Wiki atualizada: {len(result.updates)} delta(s) aplicado(s) "
        f"(criadas={stats['created']}, atualizadas={stats['updated']}, renomeadas={stats['renamed']})."
    )
    return {"updated_campaign_db": updated_db}
