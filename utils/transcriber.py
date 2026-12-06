import os
import re
import numpy as np
import torch
import whisper
from pydub import AudioSegment
from whisper.tokenizer import get_tokenizer

# Regex para detectar alfabetos não-latinos (Cirílico, Hebraico, Árabe, Devanágari, Tailandês, Hangul, CJK)
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF\u0590-\u05FF\u0600-\u06FF\u0900-\u097F"
    r"\u0E00-\u0E7F\u1100-\u11FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]"
)

# Regex para colapsar repetições extremas de gagueira/loop (ex: "É É É É É" -> "É")
_STUTTER_LOOP_RE = re.compile(r"\b(\w+)(?:[\s,]+\1\b){3,}", re.IGNORECASE)


def _build_non_latin_suppress_tokens(whisper_model) -> list[int]:
    """
    Constrói a lista de tokens do vocabulário multilíngue do Whisper que pertencem
    a alfabetos não-latinos (russo, coreano, chinês, árabe, etc.) para suprimi-los
    diretamente nos logits do decodificador.
    Preserva tokens parciais de UTF-8 para nunca afetar acentos do português (ã, ç, é, ô).
    """
    suppress_ids = [-1]  # -1 mantém os tokens de não-fala padrão do Whisper
    try:
        tokenizer = get_tokenizer(
            whisper_model.is_multilingual,
            num_languages=getattr(whisper_model, "num_languages", 99),
            language="pt",
            task="transcribe",
        )
        enc = tokenizer.encoding
        for token_id in range(enc.n_vocab):
            try:
                token_bytes = enc.decode_single_token_bytes(token_id)
                token_str = token_bytes.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                # Ignora bytes parciais de UTF-8 (necessários para compor caracteres acentuados)
                continue
            if _FOREIGN_SCRIPT_RE.search(token_str):
                suppress_ids.append(token_id)
        print(f"🔒 Filtro anti-alucinação: {len(suppress_ids) - 1} tokens de alfabetos não-latinos bloqueados.")
    except Exception as e:
        print(f"⚠️ Não foi possível pré-filtrar tokens não-latinos ({e}). Usando supressão padrão.")
    return suppress_ids


def _normalize_words(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def _is_prompt_echo(text: str, initial_prompt: str) -> bool:
    """
    Detecta se um segmento transcrito é um eco/vazamento de frases do initial_prompt
    (independentemente do avg_logprob, pois ecos literais do prompt costumam ter logprob alto).
    """
    if not initial_prompt or not text:
        return False

    text_words = _normalize_words(text)
    if len(text_words) < 4:
        return False

    prompt_words = _normalize_words(initial_prompt)
    if len(prompt_words) < 4:
        return False

    text_joined = " ".join(text_words)
    prompt_joined = " ".join(prompt_words)

    # 1. Substring literal de 4+ palavras dentro do initial_prompt
    if text_joined in prompt_joined:
        return True

    # 2. Sobreposição de 4-gramas com a metade final do initial_prompt (onde o eco ocorre com maior frequência)
    tail_words = prompt_words[len(prompt_words) // 2 :]
    if len(tail_words) >= 4:
        tail_4grams = {tuple(tail_words[i : i + 4]) for i in range(len(tail_words) - 3)}
        for i in range(len(text_words) - 3):
            if tuple(text_words[i : i + 4]) in tail_4grams:
                return True

    # 3. Sobreposição de 5-gramas com qualquer parte do initial_prompt
    if len(text_words) >= 5 and len(prompt_words) >= 5:
        prompt_5grams = {tuple(prompt_words[i : i + 5]) for i in range(len(prompt_words) - 4)}
        for i in range(len(text_words) - 4):
            if tuple(text_words[i : i + 5]) in prompt_5grams:
                return True

    return False


def _clean_segment_text(text: str) -> str:
    """Remove caracteres corrompidos ou de alfabetos estrangeiros e colapsa loops de repetição."""
    text = text.replace("\ufffd", "")
    text = _FOREIGN_SCRIPT_RE.sub("", text)
    text = _STUTTER_LOOP_RE.sub(r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def _audio_segment_to_float32(speech_chunk: AudioSegment) -> np.ndarray:
    """
    Converte um AudioSegment diretamente na RAM para o vetor NumPy float32 (16kHz Mono)
    esperado pelo Whisper, eliminando a escrita de 'temp_chunk.wav' no disco e
    evitando abrir subprocessos do ffmpeg a cada chunk.
    """
    if speech_chunk.frame_rate != 16000:
        speech_chunk = speech_chunk.set_frame_rate(16000)
    if speech_chunk.channels != 1:
        speech_chunk = speech_chunk.set_channels(1)
    if speech_chunk.sample_width != 2:
        speech_chunk = speech_chunk.set_sample_width(2)
    return np.frombuffer(speech_chunk.raw_data, dtype=np.int16).astype(np.float32) / 32768.0


def load_whisper_model(model_name="medium"):
    print(f"Loading Whisper model: '{model_name}'...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: GPU not found. Process will be very slow.")
    whisper_model = whisper.load_model(model_name, device=device)
    whisper_model._pt_suppress_tokens = _build_non_latin_suppress_tokens(whisper_model)
    print(f"Whisper model loaded on '{device}'.")
    return whisper_model


def transcribe_chunk(
    speech_chunk,
    start_ms,
    speaker_name,
    whisper_model,
    initial_prompt,
):
    audio_np = _audio_segment_to_float32(speech_chunk)
    suppress_tokens = getattr(whisper_model, "_pt_suppress_tokens", [-1])

    result = whisper_model.transcribe(
        audio_np,
        language="pt",
        fp16=torch.cuda.is_available(),
        initial_prompt=initial_prompt,
        condition_on_previous_text=False,
        temperature=(0.0, 0.2),             # Impede fallback para temperaturas altas (0.6~1.0) que geram alucinações
        compression_ratio_threshold=2.0,    # Corta loops repetitivos mais cedo (padrão: 2.4)
        logprob_threshold=-1.0,             # Limiar de confiança logarítmica
        no_speech_threshold=0.6,            # Limiar de detecção de silêncio/ruído
        suppress_tokens=suppress_tokens,    # Bloqueia alfabetos não-latinos diretamente nos logits
    )

    chunk_transcripts = []
    for segment in result["segments"]:
        no_speech_prob = segment.get("no_speech_prob", 0.0)
        avg_logprob = segment.get("avg_logprob", 0.0)
        compression_ratio = segment.get("compression_ratio", 1.0)

        # Descarta segmentos que o próprio Whisper classificou como ruído/risada ou chute sem confiança
        if no_speech_prob > 0.65 and avg_logprob < -0.7:
            continue
        if avg_logprob < -1.10:
            continue
        if compression_ratio > 2.2:
            continue

        text = _clean_segment_text(segment.get("text", ""))
        if not text:
            continue

        # Evita vazamento/eco de frases do initial_prompt (mesmo quando o Whisper atribui logprob alto)
        if _is_prompt_echo(text, initial_prompt):
            continue

        corrected_start = (start_ms / 1000.0) + segment["start"]
        chunk_transcripts.append({
            "speaker": speaker_name,
            "start": corrected_start,
            "text": text,
        })

    return chunk_transcripts
