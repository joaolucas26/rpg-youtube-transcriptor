import operator
from typing import Annotated, Any, Optional
from typing_extensions import NotRequired, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class InputState(TypedDict):
    """Configuracoes e caminhos fornecidos na entrada do grafo."""

    audio_source: NotRequired[str]
    samples_dir: NotRequired[str]
    campaign_name: str
    session_id: str
    campaign_db_path: str
    prompt_path: NotRequired[str]
    output_dir: str
    existing_transcript_path: NotRequired[Optional[str]]
    existing_chronicle_path: NotRequired[Optional[str]]


class CampaignState(InputState):
    """Estado global que atravessa todo o fluxo principal da sessao."""

    # Artefatos intermediarios
    transcript_path: NotRequired[str]
    chunks: NotRequired[list[str]]
    campaign_db: NotRequired[dict[str, Any]]
    candidate_entities: Annotated[list[dict[str, Any]], operator.add]
    approved_entities: NotRequired[list[dict[str, Any]]]
    chronicle: NotRequired[str]

    # Controle de fluxo e loops (Editor <-> Validador)
    tldr_draft: NotRequired[str]
    validation_feedback: NotRequired[str]
    is_tldr_valid: NotRequired[bool]
    editor_retries: NotRequired[int]

    # Saidas finais
    updated_campaign_db: NotRequired[dict[str, Any]]
    final_tldr: NotRequired[str]
    highlights: NotRequired[list[dict[str, Any]]]
    image_prompts: NotRequired[list[dict[str, Any]]]
    saved_files: NotRequired[list[str]]


class ChunkExtractorOutputState(TypedDict):
    """Saida publica de cada worker paralelo (evita colisao em campaign_db)."""

    candidate_entities: Annotated[list[dict[str, Any]], operator.add]


class ChunkExtractorState(TypedDict):
    """Estado privado de cada worker paralelo do entity_extractor (via Send)."""

    chunk_index: int
    chunk_text: str
    campaign_db: dict[str, Any]
    messages: Annotated[list[BaseMessage], add_messages]
    candidate_entities: Annotated[list[dict[str, Any]], operator.add]
