import json
from pathlib import Path
from typing import Any

from agentic.states import CampaignState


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

    print(f"[save_outputs] {len(saved_files)} arquivo(s) salvo(s).")
    return {"saved_files": saved_files}
