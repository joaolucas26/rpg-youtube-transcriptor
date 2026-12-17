from langgraph.graph import END, START, StateGraph

from agentic.nodes import ingest_audio, load_chunks, save_outputs
from agentic.states import CampaignState, InputState

builder = (
    StateGraph(CampaignState, input_schema=InputState)
    .add_node("ingest_audio", ingest_audio)
    .add_node("load_chunks", load_chunks)
    .add_node("save_outputs", save_outputs)
    .add_edge(START, "ingest_audio")
    .add_edge("ingest_audio", "load_chunks")
    .add_edge("load_chunks", "save_outputs")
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
        }
    )
    print(f"Total de chunks gerados: {len(result.get('chunks', []))}")
    print(f"Arquivos salvos: {result.get('saved_files', [])}")
