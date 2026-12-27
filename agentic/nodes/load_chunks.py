import json
import os
import re
from typing import Any

from agentic.states import CampaignState

# Formato gerado pelo pipeline de transcricao: [00:00:00,138] Speaker: Texto
LINE_PATTERN = re.compile(
    r"^\[(?:\d{2}:\d{2}:\d{2}(?:,\d{3})?)\]\s*([^:]+):\s*(.*)$"
)

SHORT_INTERJECTIONS = {
    "a",
    "ah",
    "aha",
    "aham",
    "ai",
    "e",
    "eh",
    "ei",
    "ham",
    "hm",
    "hmm",
    "hum",
    "nao",
    "não",
    "o",
    "oh",
    "oi",
    "ok",
    "opa",
    "sim",
    "ta",
    "tá",
    "uh",
    "uhum",
    "uau",
    "é",
}

DEFAULT_CHUNK_MAX_CHARS = 38000
DEFAULT_OVERLAP_TURNS = 3


def _is_short_interjection(text: str) -> bool:
    normalized = re.sub(r"[^\w\sáéíóúâêôãõçÁÉÍÓÚÂÊÔÃÕÇ]", "", text).strip().lower()
    if not normalized:
        return True
    words = normalized.split()
    return len(words) <= 2 and all(w in SHORT_INTERJECTIONS for w in words)


def _parse_and_group_turns(raw_text: str) -> list[str]:
    """Remove timestamps/interjeicoes curtas e agrupa falas consecutivas do mesmo speaker.

    Suporta tanto transcricoes com '[HH:MM:SS,mmm] Speaker: texto' quanto texto corrido sem speaker.
    """
    turns: list[tuple[str, str]] = []

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        match = LINE_PATTERN.match(line)
        if match:
            speaker = match.group(1).strip()
            utterance = match.group(2).strip()
            if _is_short_interjection(utterance):
                continue

            if turns and turns[-1][0] == speaker:
                prev_speaker, prev_text = turns[-1]
                turns[-1] = (prev_speaker, f"{prev_text} {utterance}")
            else:
                turns.append((speaker, utterance))
        else:
            if _is_short_interjection(line):
                continue
            # Se ja havia falas com speaker, anexa continuacao; se for texto corrido, mantem cada linha
            if turns and turns[-1][0]:
                prev_speaker, prev_text = turns[-1]
                turns[-1] = (prev_speaker, f"{prev_text} {line}")
            else:
                turns.append(("", line))

    return [f"{speaker}: {text}" if speaker else text for speaker, text in turns]


def _split_into_chunks(
    turns: list[str],
    max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
    overlap_turns: int = DEFAULT_OVERLAP_TURNS,
) -> list[str]:
    """Divide as falas agrupadas em blocos cronologicos com overlap entre turnos."""
    chunks: list[str] = []
    current_lines: list[str] = []
    current_len = 0

    for turn in turns:
        turn_len = len(turn) + 1
        if current_lines and current_len + turn_len > max_chars:
            chunks.append("\n".join(current_lines))
            overlap = current_lines[-overlap_turns:] if overlap_turns > 0 else []
            current_lines = [*overlap, turn]
            current_len = sum(len(line) + 1 for line in current_lines)
        else:
            current_lines.append(turn)
            current_len += turn_len

    if current_lines:
        chunks.append("\n".join(current_lines))

    return chunks


def _load_campaign_db(db_path: str) -> dict[str, Any]:
    if db_path and os.path.exists(db_path):
        with open(db_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"entities": {}}


def load_chunks(state: CampaignState) -> dict[str, Any]:
    """No deterministico: limpa a transcricao, gera chunks cronologicos e carrega o campaign_db."""
    transcript_path = state["transcript_path"]
    if not os.path.exists(transcript_path):
        raise FileNotFoundError(f"Arquivo de transcricao nao encontrado: {transcript_path}")

    with open(transcript_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    grouped_turns = _parse_and_group_turns(raw_text)
    chunks = _split_into_chunks(grouped_turns)
    campaign_db = _load_campaign_db(state["campaign_db_path"])

    print(
        f"[load_chunks] {len(grouped_turns)} turnos agrupados -> {len(chunks)} chunks cronologicos."
    )
    return {
        "chunks": chunks,
        "campaign_db": campaign_db,
    }
