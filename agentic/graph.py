import sqlite3
from pathlib import Path
from typing import get_args

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Send

from agentic.config import MAX_CONCURRENCY
from agentic.cost_tracker import cost_tracker
from agentic.nodes import (
    build_entity_extractor,
    chronicler,
    editor,
    entity_reconciler,
    highlight_detector,
    human_review_entities,
    image_prompt_creator,
    ingest_audio,
    librarian,
    load_chronicle,
    load_chunks,
    route_after_validation,
    save_outputs,
    validator,
)
from agentic.schemas import EntityType
from agentic.states import CampaignState, InputState


def route_entry(state: CampaignState) -> str:
    """Conditional Entry Point: escolhe entre fluxo completo (audio/transcricao) ou atalho por resumo pronto."""
    if state.get("existing_chronicle_path"):
        return "load_chronicle"
    return "ingest_audio"


def dispatch_chunks(state: CampaignState) -> list[Send]:
    """Fan-out (Map): dispara um worker entity_extractor em paralelo para cada chunk."""
    chunks = state.get("chunks") or []
    campaign_db = state.get("campaign_db") or {}
    return [
        Send(
            "entity_extractor",
            {
                "chunk_index": idx,
                "chunk_text": chunk,
                "campaign_db": campaign_db,
                "messages": [],
                "candidate_entities": [],
            },
        )
        for idx, chunk in enumerate(chunks, start=1)
    ]


def _create_default_checkpointer(db_path: str = "outputs/langgraph_checkpoints.sqlite"):
    """Usa SqliteSaver em disco se langgraph-checkpoint-sqlite estiver instalado; senao MemorySaver."""
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver

        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, check_same_thread=False)
        return SqliteSaver(conn)
    except ImportError:
        return MemorySaver()


def _is_session_completed(output_dir: str, session_id: str) -> bool:
    session_dir = Path(output_dir) / session_id
    return (
        (session_dir / f"{session_id}_cronica.md").exists()
        and (session_dir / f"{session_id}_tldr.txt").exists()
    )


def build_graph(checkpointer=None):
    """Constroi e compila o grafo principal da campanha."""
    entity_extractor_graph = build_entity_extractor()
    active_checkpointer = (
        checkpointer if checkpointer is not None else _create_default_checkpointer()
    )

    builder = (
        StateGraph(CampaignState, input_schema=InputState)
        .add_node("ingest_audio", ingest_audio)
        .add_node("load_chunks", load_chunks)
        .add_node("load_chronicle", load_chronicle)
        .add_node("entity_extractor", entity_extractor_graph)
        .add_node("entity_reconciler", entity_reconciler)
        .add_node("human_review_entities", human_review_entities)
        .add_node("chronicler", chronicler)
        .add_node("librarian", librarian)
        .add_node("editor", editor)
        .add_node("validator", validator)
        .add_node("highlight_detector", highlight_detector)
        .add_node("image_prompt_creator", image_prompt_creator)
        .add_node("save_outputs", save_outputs, defer=True)
        .add_conditional_edges(
            START,
            route_entry,
            {"ingest_audio": "ingest_audio", "load_chronicle": "load_chronicle"},
        )
        .add_edge("ingest_audio", "load_chunks")
        .add_conditional_edges("load_chunks", dispatch_chunks, ["entity_extractor"])
        .add_edge("entity_extractor", "entity_reconciler")
        .add_edge("entity_reconciler", "human_review_entities")
        .add_edge("human_review_entities", "chronicler")
        .add_edge("chronicler", "librarian")
        .add_edge("load_chronicle", "librarian")
        # Bifurcacao paralela: Trilha A (editor <-> validator) e Trilha B (highlight_detector -> image_prompt_creator)
        .add_edge("librarian", "editor")
        .add_edge("librarian", "highlight_detector")
        .add_edge("editor", "validator")
        .add_conditional_edges(
            "validator",
            route_after_validation,
            {"editor": "editor", "save_outputs": "save_outputs"},
        )
        .add_edge("highlight_detector", "image_prompt_creator")
        .add_edge("image_prompt_creator", "save_outputs")
        .add_edge("save_outputs", END)
    )
    return builder.compile(checkpointer=active_checkpointer)


def _pick_category_cli(current_type: str) -> str:
    valid_types = list(get_args(EntityType))
    print("  Categorias disponiveis:")
    for i, cat in enumerate(valid_types, start=1):
        print(f"    {i}. {cat}")
    choice = input(f"  Nova categoria [numero ou nome | Enter=manter '{current_type}']: ").strip()
    if not choice:
        return current_type
    if choice.isdigit():
        idx = int(choice) - 1
        if 0 <= idx < len(valid_types):
            return valid_types[idx]
    if choice in valid_types:
        return choice
    print(f"  Categoria invalida '{choice}', mantendo '{current_type}'.")
    return current_type


def _collect_human_review_cli(entities_to_review: list[dict]) -> dict[str, dict]:
    """Interface de terminal para coletar decisoes humanas quando o grafo pausa no interrupt()."""
    print("\n=== REVISAO HUMANA SOLICITADA ===")
    decisions: dict[str, dict] = {}
    for ent in entities_to_review:
        idx = str(ent["index"])
        print(f"\nEntidade proposta: {ent['name']} ({ent['type']})")
        print(f"  Descricao: {ent['description']}")
        if ent.get("aliases"):
            print(f"  Aliases capturados: {ent['aliases']}")

        for reason in ent.get("trigger_reasons") or []:
            print(f"  Motivo da revisao: {reason}")

        questions = ent.get("review_questions") or []
        if questions:
            for q in questions:
                print(f"  Duvida do agente: {q}")
        else:
            print("  Duvida do agente: (agente marcou revisao sem pergunta detalhada)")

        similar_in_db = ent.get("similar_in_db") or []
        if similar_in_db:
            print("  Parecidas ja existentes no campaign_db:")
            for m in similar_in_db:
                pct = int(m["score"] * 100)
                desc = f" — {m['description']}" if m.get("description") else ""
                print(f"    * '{m['name']}' ({m['type']}, {pct}%){desc}")

        merge_hint = (
            f" | 'm'=unificar com '{similar_in_db[0]['name']}'" if similar_in_db else ""
        )
        answer = input(
            f"  Acao [Enter=aprovar | 'd'=descartar | 'c'=alterar categoria{merge_hint} | ou digite o nome oficial]: "
        ).strip()
        if not answer:
            decisions[idx] = {"action": "approve"}
        elif answer.lower() == "d":
            decisions[idx] = {"action": "discard"}
        elif answer.lower() == "c":
            new_type = _pick_category_cli(ent.get("type", ""))
            decisions[idx] = {"action": "retype", "new_type": new_type}
        elif answer.lower() == "m" and similar_in_db:
            decisions[idx] = {"action": "rename", "new_name": similar_in_db[0]["name"]}
        else:
            decisions[idx] = {"action": "rename", "new_name": answer}
    return decisions


if __name__ == "__main__":
    graph: CompiledStateGraph[CampaignState, None, InputState, CampaignState] = build_graph()

    transcripts_dir = Path("campaigns/starfinder/inputs/transcricoes")
    transcript_files = sorted(transcripts_dir.glob("*.txt"))

    if not transcript_files:
        raise FileNotFoundError(f"Nenhuma transcricao .txt encontrada em {transcripts_dir}")

    output_dir = "campaigns/starfinder/outputs"
    for transcript_file in transcript_files:
        session_id = transcript_file.stem.lower().replace(" ", "_")
        if _is_session_completed(output_dir, session_id):
            print(f"\n[skip] {session_id} ja processada em '{output_dir}/{session_id}'. Pulando.")
            continue

        print(f"\n================ INICIANDO {session_id.upper()} ({transcript_file.name}) ================")
        cost_tracker.reset()
        run_config = {
            "max_concurrency": MAX_CONCURRENCY,
            "configurable": {"thread_id": f"starfinder_{session_id}"},
        }
        result = graph.invoke(
            {
                "audio_source": "",
                "samples_dir": "campaigns/starfinder/inputs/sample_audios",
                "campaign_name": "starfinder",
                "session_id": session_id,
                "campaign_db_path": "campaigns/starfinder/campaign_db.json",
                "prompt_path": "agentic/prompts/prompts.yaml",
                "output_dir": output_dir,
                "existing_transcript_path": str(transcript_file),
            },
            config=run_config,
        )

        while "__interrupt__" in result:
            interrupt_payload = result["__interrupt__"][0].value
            entities_to_review = interrupt_payload.get("entities_to_review", [])
            decisions = _collect_human_review_cli(entities_to_review)
            result = graph.invoke(Command(resume=decisions), config=run_config)

        candidates = result.get("candidate_entities", [])
        approved = result.get("approved_entities", [])
        print(f"\n[{session_id}] Total de chunks gerados: {len(result.get('chunks', []))}")
        print(
            f"[{session_id}] Candidatas: {len(candidates)} -> Aprovadas: {len(approved)}"
        )
        for ent in approved:
            print(
                f"  - {ent.get('name')} ({ent.get('type')}): "
                f"{ent.get('description')} | aliases={ent.get('aliases')}"
            )
        print(f"[{session_id}] Arquivos salvos: {result.get('saved_files', [])}")
