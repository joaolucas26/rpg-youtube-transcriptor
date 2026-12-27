import os
from typing import Any

from agentic.nodes.load_chunks import _load_campaign_db
from agentic.states import CampaignState


def load_chronicle(state: CampaignState) -> dict[str, Any]:
    """No deterministico de atalho: carrega um resumo/cronica pronto + campaign_db e segue ao librarian."""
    chronicle_path = state.get("existing_chronicle_path")
    if not chronicle_path or not os.path.exists(chronicle_path):
        raise FileNotFoundError(
            f"Arquivo de resumo/cronica nao encontrado: {chronicle_path}"
        )

    with open(chronicle_path, "r", encoding="utf-8") as f:
        chronicle_text = f.read().strip()

    campaign_db = _load_campaign_db(state["campaign_db_path"])
    print(
        f"[load_chronicle] Resumo/cronica carregado de '{chronicle_path}' "
        f"({len(chronicle_text)} chars) — pulando transcricao/extracao/cronista direto para o librarian."
    )
    return {
        "chronicle": chronicle_text,
        "campaign_db": campaign_db,
    }
