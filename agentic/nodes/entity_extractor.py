from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agentic.llm import get_llm
from agentic.states import ChunkExtractorOutputState, ChunkExtractorState
from agentic.tools import EXTRACTOR_TOOLS
from utils.utils import _load_base_prompt

PROMPTS_YAML_PATH = str(Path(__file__).resolve().parent.parent / "prompts" / "prompts.yaml")
MAX_TOOL_ITERATIONS = 4


def _format_cast_block(campaign_db: dict[str, Any]) -> str:
    cast = campaign_db.get("cast") or campaign_db.get("players") or []
    if isinstance(cast, dict):
        return "\n".join(f"- {k}: {v}" for k, v in cast.items()) or "- (nao informado)"
    if isinstance(cast, list) and cast:
        return "\n".join(f"- {item}" for item in cast)
    return "- (nao informado)"


def _format_known_entities(campaign_db: dict[str, Any]) -> str:
    raw = campaign_db.get("entities", {})
    names: list[str] = []
    if isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(value, dict):
                names.append(str(value.get("nome") or value.get("name") or key))
            else:
                names.append(str(key))
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                name = item.get("nome") or item.get("name")
                if name:
                    names.append(str(name))
    return ", ".join(sorted(set(names))) if names else "(nenhuma entidade oficial cadastrada ainda)"


def _build_extractor_system_prompt(campaign_db: dict[str, Any]) -> str:
    off_game_terms = campaign_db.get("off_game_terms") or [
        "Foundry",
        "Discord",
        "microfone",
        "WhatsApp",
    ]
    off_game = ", ".join(str(t) for t in off_game_terms)

    return _load_base_prompt(
        PROMPTS_YAML_PATH,
        prompt_key="entity_extractor",
        campaign_name=campaign_db.get("campaign_name", "Campanha de RPG"),
        system_name=campaign_db.get("system_name", "RPG de Mesa"),
        cast_block=_format_cast_block(campaign_db),
        off_game=off_game,
    )


def extractor_agent(state: ChunkExtractorState) -> dict[str, Any]:
    """No do modelo dentro do subgrafo: decide quais tools chamar ou encerra o chunk."""
    messages = list(state.get("messages") or [])
    chunk_index = state["chunk_index"]

    ai_turns = sum(1 for msg in messages if isinstance(msg, AIMessage))
    if ai_turns >= MAX_TOOL_ITERATIONS:
        print(
            f"[entity_extractor][chunk {chunk_index}] Limite de {MAX_TOOL_ITERATIONS} iteracoes atingido."
        )
        return {
            "messages": [
                AIMessage(
                    content=f"Chunk {chunk_index}: limite maximo de iteracoes de ferramentas atingido."
                )
            ]
        }

    llm_with_tools = get_llm("entity_extractor").bind_tools(EXTRACTOR_TOOLS)

    if not messages:
        print(
            f"[entity_extractor][chunk {chunk_index}] Iniciando analise "
            f"({len(state['chunk_text'])} chars)..."
        )
        campaign_db = state.get("campaign_db") or {}
        system_prompt = _build_extractor_system_prompt(campaign_db)
        known_entities = _format_known_entities(campaign_db)

        initial_messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=(
                    f"Entidades já conhecidas no banco oficial:\n{known_entities}\n\n"
                    f"--- TRECHO {chunk_index} DA TRANSCRIÇÃO ---\n"
                    f"{state['chunk_text']}"
                )
            ),
        ]
        response = llm_with_tools.invoke(initial_messages)
        tool_calls = getattr(response, "tool_calls", None) or []
        if tool_calls:
            names = [tc["name"] for tc in tool_calls]
            print(
                f"[entity_extractor][chunk {chunk_index}] Chamando {len(tool_calls)} tool(s): {names}"
            )
        else:
            print(
                f"[entity_extractor][chunk {chunk_index}] Finalizado sem chamar tools."
            )
        return {"messages": [*initial_messages, response]}

    response = llm_with_tools.invoke(messages)
    tool_calls = getattr(response, "tool_calls", None) or []
    if tool_calls:
        names = [tc["name"] for tc in tool_calls]
        print(
            f"[entity_extractor][chunk {chunk_index}] Chamando {len(tool_calls)} tool(s): {names}"
        )
    else:
        total_local = len(state.get("candidate_entities") or [])
        print(
            f"[entity_extractor][chunk {chunk_index}] Finalizado ({total_local} candidata(s) aceita(s))."
        )
    return {"messages": [response]}


def build_entity_extractor():
    builder: StateGraph[ChunkExtractorState, None, ChunkExtractorState, ChunkExtractorOutputState] = (
        StateGraph(ChunkExtractorState, output_schema=ChunkExtractorOutputState)
        .add_node("extractor_agent", extractor_agent)
        .add_node("tools", ToolNode(EXTRACTOR_TOOLS))
        .add_edge(START, "extractor_agent")
        .add_conditional_edges("extractor_agent", tools_condition)
        .add_edge("tools", "extractor_agent")
    )
    return builder.compile()
