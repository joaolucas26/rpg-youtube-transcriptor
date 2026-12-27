from typing import Any

from langgraph.types import interrupt

from agentic.states import CampaignState
from agentic.tools import _best_entity_score, _iter_db_entities, _normalize

DB_SIMILARITY_MIN = 0.62
DB_EXACT_THRESHOLD = 0.99


def _find_similar_in_db(
    entity_name: str,
    aliases: list[str],
    campaign_db: dict[str, Any],
) -> list[dict[str, Any]]:
    """Busca entidades parecidas ja cadastradas no campaign_db para dar contexto ao humano no HITL."""
    raw_entities = campaign_db.get("entities", {})
    db_by_norm: dict[str, dict[str, Any]] = {}
    if isinstance(raw_entities, dict):
        for k, v in raw_entities.items():
            if isinstance(v, dict):
                n = str(v.get("name") or v.get("nome") or k)
                db_by_norm[_normalize(n)] = v

    queries = [entity_name, *(aliases or [])]
    matches: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for db_ent in _iter_db_entities(campaign_db):
        db_name = db_ent["nome"]
        best_score = max((_best_entity_score(q, db_ent) for q in queries if q), default=0.0)
        if best_score >= DB_SIMILARITY_MIN and db_name not in seen_names:
            seen_names.add(db_name)
            full_card = db_by_norm.get(_normalize(db_name), {})
            matches.append(
                {
                    "name": db_name,
                    "type": db_ent["tipo"],
                    "score": round(best_score, 3),
                    "description": str(
                        full_card.get("description") or full_card.get("descricao") or ""
                    ),
                }
            )

    matches.sort(key=lambda m: m["score"], reverse=True)
    return matches[:3]


def human_review_entities(state: CampaignState) -> dict[str, Any]:
    """No HITL seletivo: pausa com interrupt() quando o modelo marca duvida ou ha nome parecido no DB."""
    approved = list(state.get("approved_entities") or [])
    campaign_db = state.get("campaign_db") or {}

    entities_to_review: list[dict[str, Any]] = []

    for idx, ent in enumerate(approved):
        name = str(ent.get("name", "")).strip()
        aliases = list(ent.get("aliases") or [])
        questions = [str(q).strip() for q in (ent.get("review_questions") or []) if str(q).strip()]
        similar_in_db = _find_similar_in_db(name, aliases, campaign_db)

        near_db_matches = [
            m
            for m in similar_in_db
            if DB_SIMILARITY_MIN <= m["score"] < DB_EXACT_THRESHOLD
            and _normalize(m["name"]) != _normalize(name)
        ]

        llm_flagged = bool(ent.get("needs_review"))
        auto_flagged = bool(near_db_matches)

        if llm_flagged or auto_flagged:
            reasons: list[str] = []
            if llm_flagged:
                reasons.append("Marcada com duvida pelo entity_reconciler")
            if auto_flagged:
                top_m = near_db_matches[0]
                reasons.append(
                    f"Possivel duplicata de '{top_m['name']}' ja no banco "
                    f"(similaridade {int(top_m['score'] * 100)}%)"
                )

            if not questions and auto_flagged:
                top_m = near_db_matches[0]
                questions.append(
                    f"'{name}' e a mesma entidade que '{top_m['name']}' ja cadastrada no banco, ou e uma entidade nova?"
                )

            entities_to_review.append(
                {
                    "index": idx,
                    "name": name,
                    "type": ent.get("type", ""),
                    "description": ent.get("description", ""),
                    "aliases": aliases,
                    "trigger_reasons": reasons,
                    "review_questions": questions,
                    "similar_in_db": similar_in_db,
                }
            )

    if not entities_to_review:
        print(
            "[human_review_entities] Nenhuma entidade marcada para revisao. Seguindo automaticamente."
        )
        return {}

    payload = {"entities_to_review": entities_to_review}

    # Pausa o grafo aqui; ao retomar com Command(resume=decisions), o valor volta nesta variavel
    decisions: dict[str, dict[str, Any]] = interrupt(payload) or {}

    updated_entities: list[dict[str, Any]] = []
    discarded_count = 0
    renamed_count = 0
    retyped_count = 0

    for idx, ent in enumerate(approved):
        entity_copy = dict(ent)
        decision = decisions.get(str(idx)) or decisions.get(ent.get("name", ""))

        if decision:
            action = str(decision.get("action", "approve")).strip().lower()
            if action == "discard":
                discarded_count += 1
                continue
            if action == "rename":
                new_name = str(decision.get("new_name", "")).strip()
                old_name = str(entity_copy.get("name", "")).strip()
                if new_name and new_name != old_name:
                    aliases = list(entity_copy.get("aliases") or [])
                    if old_name and old_name not in aliases:
                        aliases.append(old_name)
                    entity_copy["name"] = new_name
                    entity_copy["aliases"] = [a for a in aliases if a != new_name]
                    renamed_count += 1
            if action == "retype" or decision.get("new_type"):
                new_type = str(decision.get("new_type", "")).strip()
                if new_type and new_type != entity_copy.get("type"):
                    entity_copy["type"] = new_type
                    retyped_count += 1

        entity_copy["needs_review"] = False
        entity_copy["review_questions"] = []
        updated_entities.append(entity_copy)

    print(
        f"[human_review_entities] Revisao concluida: "
        f"{len(updated_entities)} mantida(s), {renamed_count} renomeada(s), "
        f"{retyped_count} recategorizada(s), {discarded_count} descartada(s)."
    )
    return {"approved_entities": updated_entities}
