from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agentic.config import MAX_CONCURRENCY
from agentic.nodes import entity_extractor, ingest_audio, load_chunks, save_outputs
from agentic.states import CampaignState, InputState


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


builder = (
    StateGraph(CampaignState, input_schema=InputState)
    .add_node("ingest_audio", ingest_audio)
    .add_node("load_chunks", load_chunks)
    .add_node("entity_extractor", entity_extractor)
    .add_node("save_outputs", save_outputs)
    .add_edge(START, "ingest_audio")
    .add_edge("ingest_audio", "load_chunks")
    .add_conditional_edges("load_chunks", dispatch_chunks, ["entity_extractor"])
    .add_edge("entity_extractor", "save_outputs")
    .add_edge("save_outputs", END)
)

graph = builder.compile()


if __name__ == "__main__":
    result = graph.invoke(
        {
            "audio_source": "",
            "samples_dir": "campaigns/starfinder/inputs/sample_audios",
            "campaign_name": "starfinder",
            "session_id": "sessao_09",
            "campaign_db_path": "campaigns/starfinder/campaign_db.json",
            "prompt_path": "inputs/llm_prompt.txt",
            "output_dir": "outputs/test_run",
            "existing_transcript_path": "campaigns/starfinder/outputs/sessao_09/transcriptions/sessao_09.txt",
        },
        config={"max_concurrency": MAX_CONCURRENCY},
    )
    candidates = result.get("candidate_entities", [])
    print(f"Total de chunks gerados: {len(result.get('chunks', []))}")
    print(f"Candidatas coletadas: {len(candidates)}")
    for ent in candidates:
        print(
            f"  - [chunk {ent.get('chunk_index')}] {ent.get('nome')} ({ent.get('tipo')}): "
            f"{ent.get('descricao')} | apelidos={ent.get('apelidos')}"
        )
    print(f"Arquivos salvos: {result.get('saved_files', [])}")
