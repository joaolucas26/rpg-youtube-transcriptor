import json
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Annotated, Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

GENERIC_NOUNS = {
    "aliado",
    "amigo",
    "arma",
    "batalha",
    "bicho",
    "bolo",
    "cachorro",
    "cara",
    "carta",
    "chefe",
    "cidade",
    "coisa",
    "combate",
    "criatura",
    "dinheiro",
    "efeito",
    "energia",
    "equipe",
    "espada",
    "estacao",
    "evento",
    "faccao",
    "fala",
    "ficha",
    "fragmento",
    "gente",
    "grupo",
    "guerra",
    "heroi",
    "homem",
    "inimigo",
    "item",
    "jogador",
    "jogadores",
    "laboratorio",
    "lider",
    "local",
    "lugar",
    "luta",
    "magia",
    "mapa",
    "mestre",
    "missao",
    "monstro",
    "mulher",
    "mundo",
    "nave",
    "npc",
    "objeto",
    "organizacao",
    "pao",
    "parte",
    "party",
    "peixe",
    "personagem",
    "pessoa",
    "planeta",
    "planta",
    "poder",
    "ponto",
    "porta",
    "recurso",
    "sala",
    "sessao",
    "sistema",
    "sonho",
    "tempo",
    "time",
    "transmissao",
    "vida",
    "vilao",
    "visao",
}

UNCERTAINTY_OR_JOKE_PATTERN = re.compile(
    r"\b("
    r"talvez|possivelmente|provavelmente|incerto|incerta|incerteza|"
    r"nao esta claro|nao fica claro|sem certeza|parece ser um erro|"
    r"chute fonetico|erro fonetico|ruido fonetico|erro de transcricao|"
    r"piada|meme|zoeira|brincadeira|ironia|sarcasmo|"
    r"off[\s-]?game|fora do jogo|referencia externa|cultura pop"
    r")\b"
)

SEARCH_MIN_SCORE = 0.55
DUPLICATE_SCORE_THRESHOLD = 0.88


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", ascii_text).strip().lower()


def _similarity(a: str, b: str) -> float:
    norm_a, norm_b = _normalize(a), _normalize(b)
    if not norm_a or not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0
    return SequenceMatcher(None, norm_a, norm_b).ratio()


def _iter_db_entities(campaign_db: dict[str, Any]) -> list[dict[str, Any]]:
    """Extrai entidades do campaign_db suportando formato dict ou list."""
    raw = campaign_db.get("entities", campaign_db) if isinstance(campaign_db, dict) else []
    entities: list[dict[str, Any]] = []

    if isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(value, dict):
                entities.append(
                    {
                        "nome": value.get("nome") or value.get("name") or str(key),
                        "tipo": value.get("tipo") or value.get("type") or "Desconhecido",
                        "apelidos": value.get("apelidos") or value.get("aliases") or [],
                    }
                )
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                entities.append(
                    {
                        "nome": item.get("nome") or item.get("name") or "",
                        "tipo": item.get("tipo") or item.get("type") or "Desconhecido",
                        "apelidos": item.get("apelidos") or item.get("aliases") or [],
                    }
                )
    return entities


def _best_entity_score(query: str, entity: dict[str, Any]) -> float:
    candidates = [entity.get("nome", "")]
    candidates.extend(entity.get("apelidos", []) or [])
    return max((_similarity(query, c) for c in candidates if c), default=0.0)


def _clean_aliases(nome: str, apelidos: list[str] | None) -> list[str]:
    """Remove aliases vazios, curtos (<3 chars), duplicados, iguais ao nome ou genericos."""
    if not apelidos:
        return []

    seen = {_normalize(nome)}
    cleaned: list[str] = []

    for alias in apelidos:
        if not isinstance(alias, str):
            continue
        raw = alias.strip()
        norm = _normalize(raw)
        if len(norm) < 3:
            continue
        if norm in seen or norm in GENERIC_NOUNS:
            continue
        seen.add(norm)
        cleaned.append(raw)

    return cleaned


def _find_matches(
    query: str,
    campaign_db: dict[str, Any],
    candidate_entities: list[dict[str, Any]],
    chunk_index: int,
    min_score: float = SEARCH_MIN_SCORE,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    for ent in _iter_db_entities(campaign_db):
        score = _best_entity_score(query, ent)
        if score >= min_score:
            results.append(
                {
                    "nome": ent["nome"],
                    "tipo": ent["tipo"],
                    "score": round(score, 3),
                    "fonte": "campaign_db",
                }
            )

    for ent in candidate_entities or []:
        score = _best_entity_score(query, ent)
        if score >= min_score:
            src_chunk = ent.get("chunk_index", chunk_index)
            results.append(
                {
                    "nome": ent.get("nome", ""),
                    "tipo": ent.get("tipo", "Desconhecido"),
                    "score": round(score, 3),
                    "fonte": f"chunk_{src_chunk}",
                }
            )

    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:5]


@tool
def find_similar_entities(
    query: str,
    campaign_db: Annotated[dict[str, Any], InjectedState("campaign_db")],
    candidate_entities: Annotated[list[dict[str, Any]], InjectedState("candidate_entities")],
    chunk_index: Annotated[int, InjectedState("chunk_index")],
) -> str:
    """Busca entidades semelhantes no banco oficial da campanha e nas candidatas ja registradas.

    Use esta ferramenta ANTES de propor uma entidade candidata para verificar se ela ja existe
    com grafia oficial ou semelhante (ex.: erro fonetico do Whisper).

    Args:
        query: Nome ou apelido da entidade mencionada na transcricao.
    """
    matches = _find_matches(
        query=query,
        campaign_db=campaign_db,
        candidate_entities=candidate_entities,
        chunk_index=chunk_index,
    )
    print(f"[find_similar_entities][chunk {chunk_index}] query='{query}' -> {len(matches)} match(es)")
    if not matches:
        return json.dumps(
            {"encontradas": [], "mensagem": "Nenhuma entidade semelhante encontrada."},
            ensure_ascii=False,
        )
    return json.dumps({"encontradas": matches}, ensure_ascii=False)


@tool
def propose_candidate_entity(
    nome: str,
    tipo: str,
    descricao: str,
    apelidos: list[str] | None = None,
    campaign_db: Annotated[dict[str, Any], InjectedState("campaign_db")] = None,
    candidate_entities: Annotated[list[dict[str, Any]], InjectedState("candidate_entities")] = None,
    chunk_index: Annotated[int, InjectedState("chunk_index")] = 0,
    tool_call_id: Annotated[str, InjectedToolCallId] = "",
) -> Command:
    """Propoe uma NOVA entidade propria candidata encontrada no trecho da sessao.

    A entidade fica apenas na lista temporaria de candidatas em memoria para
    reconciliacao posterior (nao grava no banco oficial da campanha).
    Nao use para substantivos comuns genericos, piadas, referencias externas,
    fala off-game ou palpites foneticos incertos.

    Args:
        nome: Nome proprio da entidade.
        tipo: Categoria da entidade (ex.: NPC, PJ, Local, Faccao, Item, Criatura, Evento).
        descricao: Descricao objetiva do papel ou fato relevante sobre a entidade no trecho.
        apelidos: Lista opcional de outros nomes ou variacoes usadas para a mesma entidade.
    """
    clean_name = nome.strip()
    norm_name = _normalize(clean_name)
    norm_desc = _normalize(descricao)

    def _reject(reason: str) -> Command:
        print(f"[propose_candidate_entity][chunk {chunk_index}] REJEITADA '{clean_name}': {reason}")
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"REJEITADA ('{clean_name}'): {reason}",
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    # 1. Validacao basica e bloqueio de substantivo comum generico
    if len(norm_name) < 2:
        return _reject("Nome vazio ou curto demais.")
    if norm_name in GENERIC_NOUNS:
        return _reject("Substantivo comum generico, nao e uma entidade propria.")

    # 2. Bloqueio de incerteza, chute fonetico, piada ou referencia externa na descricao
    if not norm_desc:
        return _reject("Descricao vazia.")
    bad_match = UNCERTAINTY_OR_JOKE_PATTERN.search(norm_desc)
    if bad_match:
        return _reject(
            f"Descricao indica incerteza, chute fonetico ou piada/referencia externa ('{bad_match.group(0)}')."
        )

    # 3. Salvar apenas entidades novas (checa banco oficial e candidatas ja registradas)
    existing = _find_matches(
        query=clean_name,
        campaign_db=campaign_db or {},
        candidate_entities=candidate_entities or [],
        chunk_index=chunk_index,
        min_score=DUPLICATE_SCORE_THRESHOLD,
    )
    if existing:
        top = existing[0]
        return _reject(
            f"Entidade ja existente como '{top['nome']}' ({top['tipo']}, score={top['score']}, fonte={top['fonte']})."
        )

    # 4. Higienizacao de apelidos
    cleaned_aliases = _clean_aliases(clean_name, apelidos)

    new_entity = {
        "nome": clean_name,
        "tipo": tipo.strip() or "Desconhecido",
        "descricao": descricao.strip(),
        "apelidos": cleaned_aliases,
        "chunk_index": chunk_index,
    }
    print(
        f"[propose_candidate_entity][chunk {chunk_index}] ACEITA '{clean_name}' "
        f"({new_entity['tipo']}) apelidos={cleaned_aliases}"
    )

    return Command(
        update={
            "candidate_entities": [new_entity],
            "messages": [
                ToolMessage(
                    content=(
                        f"CANDIDATA ADICIONADA: '{clean_name}' ({new_entity['tipo']}) "
                        f"com apelidos={cleaned_aliases}."
                    ),
                    tool_call_id=tool_call_id,
                )
            ],
        }
    )


EXTRACTOR_TOOLS = [find_similar_entities, propose_candidate_entity]
