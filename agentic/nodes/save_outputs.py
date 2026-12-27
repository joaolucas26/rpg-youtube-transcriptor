import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from agentic.cost_tracker import cost_tracker
from agentic.states import CampaignState

CATEGORY_LABELS: dict[str, str] = {
    "personagem": "Personagens Jogaveis (PJs)",
    "npc": "NPCs",
    "faccao": "Faccoes e Organizacoes",
    "local": "Locais",
    "monstro": "Monstros e Criaturas",
    "item": "Itens e Naves",
    "deus/subdeus": "Deuses e Entidades",
    "evento": "Eventos",
    "enigma": "Enigmas e Misterios",
}


def _slugify(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(c for c in decomposed if not unicodedata.combining(c))
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", ascii_text).strip("_").lower()
    return slug or "entidade"


def export_campaign_wiki(campaign_db: dict[str, Any], wiki_dir: Path) -> list[str]:
    """Exporta o campaign_db.json para paginas Markdown estilo Wikipedia + INDEX.md (0 tokens)."""
    entities = campaign_db.get("entities") or {}
    if not isinstance(entities, dict) or not entities:
        return []

    entities_dir = wiki_dir / "entities"
    entities_dir.mkdir(parents=True, exist_ok=True)

    slug_by_name: dict[str, str] = {}
    for key, card in entities.items():
        if isinstance(card, dict):
            name = str(card.get("name") or key).strip()
            slug_by_name[name.lower()] = _slugify(name)

    written_files: list[str] = []
    expected_filenames: set[str] = set()
    grouped: dict[str, list[tuple[str, str, str]]] = {}

    for key, card in sorted(entities.items(), key=lambda kv: kv[0].lower()):
        if not isinstance(card, dict):
            continue

        name = str(card.get("name") or key).strip()
        ent_type = str(card.get("type") or "outro").strip().lower()
        status = str(card.get("status") or "ativo").strip()
        description = str(card.get("description") or "").strip()
        visual = str(card.get("visual_description") or "").strip()
        aliases = [str(a).strip() for a in (card.get("aliases") or []) if str(a).strip()]
        relationships = card.get("relationships") or []
        updates = card.get("updates") or []

        slug = slug_by_name[name.lower()]
        filename = f"{slug}.md"
        expected_filenames.add(filename)
        grouped.setdefault(ent_type, []).append((name, filename, status))

        lines: list[str] = [
            f"# {name}",
            "",
            f"- **Tipo:** {ent_type}",
            f"- **Status:** `{status}`",
        ]
        if aliases:
            lines.append(f"- **Aliases:** {', '.join(aliases)}")
        lines.append("")

        if description:
            lines.extend(["## Descricao", "", description, ""])

        if visual:
            lines.extend(["## Aparencia Visual", "", visual, ""])

        if relationships:
            lines.extend(["## Relacionamentos", ""])
            for rel in relationships:
                if not isinstance(rel, dict):
                    continue
                target = str(rel.get("target") or "").strip()
                relation = str(rel.get("relation") or "").strip()
                if not target:
                    continue
                target_slug = slug_by_name.get(target.lower())
                target_label = f"[{target}]({target_slug}.md)" if target_slug else target
                lines.append(f"- **{target_label}:** {relation}")
            lines.append("")

        if updates:
            lines.extend(["## Historico por Sessao", ""])
            for upd in updates:
                if not isinstance(upd, dict):
                    continue
                sid = str(upd.get("session_id") or "sessao").strip()
                summary = str(upd.get("summary") or "").strip()
                change = str(upd.get("change") or "").strip()
                lines.append(f"### {sid}")
                if summary:
                    lines.append(summary)
                if change:
                    lines.append(f"- **Mudanca / Virada:** {change}")
                lines.append("")

        page_path = entities_dir / filename
        page_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        written_files.append(str(page_path))

    # Remove paginas orfas (ex.: fichas antigas renomeadas via replaces_name)
    for existing_md in entities_dir.glob("*.md"):
        if existing_md.name not in expected_filenames:
            existing_md.unlink()

    # Gera INDEX.md
    campaign_name = campaign_db.get("campaign_name", "Campanha de RPG")
    system_name = campaign_db.get("system_name", "RPG de Mesa")
    index_lines: list[str] = [
        f"# Wiki da Campanha — {campaign_name} ({system_name})",
        "",
        f"Total de entidades catalogadas: **{len(expected_filenames)}**",
        "",
    ]

    cast = campaign_db.get("cast") or []
    if cast:
        index_lines.extend(["## Elenco da Mesa", ""])
        for member in cast:
            index_lines.append(f"- {member}")
        index_lines.append("")

    ordered_types = list(CATEGORY_LABELS.keys()) + [
        t for t in sorted(grouped.keys()) if t not in CATEGORY_LABELS
    ]
    for cat in ordered_types:
        items = grouped.get(cat)
        if not items:
            continue
        label = CATEGORY_LABELS.get(cat, cat.title())
        index_lines.extend([f"## {label} ({len(items)})", ""])
        for name, filename, status in sorted(items, key=lambda x: x[0].lower()):
            index_lines.append(f"- [{name}](entities/{filename}) — `{status}`")
        index_lines.append("")

    index_path = wiki_dir / "INDEX.md"
    index_path.write_text("\n".join(index_lines).strip() + "\n", encoding="utf-8")
    written_files.append(str(index_path))
    return written_files


def save_outputs(state: CampaignState) -> dict[str, Any]:
    """No deterministico: grava os artefatos finais produzidos pelo grafo em disco."""
    session_id = state["session_id"]
    out_dir = Path(state["output_dir"]) / session_id
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_files: list[str] = []

    chronicle = state.get("chronicle")
    if chronicle:
        chronicle_path = out_dir / f"{session_id}_cronica.md"
        chronicle_path.write_text(chronicle, encoding="utf-8")
        saved_files.append(str(chronicle_path))

    tldr = state.get("final_tldr") or state.get("tldr_draft")
    if tldr:
        tldr_path = out_dir / f"{session_id}_tldr.txt"
        tldr_path.write_text(tldr, encoding="utf-8")
        saved_files.append(str(tldr_path))

    approved_entities = state.get("approved_entities")
    if approved_entities is not None:
        entities_path = out_dir / f"{session_id}_entidades.json"
        entities_path.write_text(
            json.dumps(approved_entities, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        saved_files.append(str(entities_path))

    updated_db = state.get("updated_campaign_db")
    if updated_db is not None:
        db_path = Path(state["campaign_db_path"])
        db_path.parent.mkdir(parents=True, exist_ok=True)
        db_path.write_text(
            json.dumps(updated_db, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        saved_files.append(str(db_path))

        wiki_dir = db_path.parent / "wiki"
        wiki_files = export_campaign_wiki(updated_db, wiki_dir)
        if wiki_files:
            saved_files.append(str(wiki_dir / "INDEX.md"))
            print(
                f"[save_outputs] Wiki Markdown atualizada: {len(wiki_files) - 1} pagina(s) + INDEX.md em '{wiki_dir}'."
            )

    highlights = state.get("highlights")
    if highlights:
        highlights_path = out_dir / f"{session_id}_highlights.json"
        highlights_path.write_text(
            json.dumps(highlights, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        saved_files.append(str(highlights_path))

    image_prompts = state.get("image_prompts")
    if image_prompts:
        img_json_path = out_dir / f"{session_id}_image_prompts.json"
        img_json_path.write_text(
            json.dumps(image_prompts, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        saved_files.append(str(img_json_path))

        md_lines = [f"# Prompts de Ilustracao (Rascunho a Lapis) — {session_id}", ""]
        for idx, item in enumerate(image_prompts, start=1):
            md_lines.extend(
                [
                    f"## {idx}. {item.get('highlight_title', 'Cena')}",
                    f"- **Emocao:** {item.get('emotion', '')}",
                    f"- **Enquadramento:** {item.get('composition_shot', '')}",
                    f"- **Legenda (PT-BR):** {item.get('caption_pt', '')}",
                    "",
                    "**Prompt (EN):**",
                    f"> {item.get('prompt_en', '')}",
                    "",
                    "**Negative Prompt (EN):**",
                    f"> {item.get('negative_prompt_en', '')}",
                    "",
                ]
            )
        img_md_path = out_dir / f"{session_id}_image_prompts.md"
        img_md_path.write_text("\n".join(md_lines), encoding="utf-8")
        saved_files.append(str(img_md_path))

    if cost_tracker.has_records():
        cost_report = cost_tracker.get_report(session_id=session_id)
        cost_json_path = out_dir / f"{session_id}_custos.json"
        cost_json_path.write_text(
            json.dumps(cost_report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        saved_files.append(str(cost_json_path))

        cost_md = cost_tracker.format_markdown(session_id=session_id)
        cost_md_path = out_dir / f"{session_id}_custos.md"
        cost_md_path.write_text(cost_md, encoding="utf-8")
        saved_files.append(str(cost_md_path))

        totals = cost_report["totals"]
        print(
            f"[save_outputs] Custos da sessao '{session_id}': "
            f"{totals['calls']} chamadas | {totals['total_tokens']:,} tokens "
            f"(in={totals['input_tokens']:,}, out={totals['output_tokens']:,}, "
            f"thinking={totals['thinking_tokens']:,}) | ~${totals['cost_usd']:.6f} USD"
        )

    print(f"[save_outputs] {len(saved_files)} arquivo(s) salvo(s).")
    return {"saved_files": saved_files}
