import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from agentic.states import CampaignState


def _is_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def _run_audio_pipeline_worker(
    audio_source: str,
    samples_dir: str,
    output_dir: str,
    session_id: str,
    whisper_model_name: str = "turbo",
    max_speakers: int = 6,
    initial_prompt_path: str = "inputs/initial_prompt.txt",
) -> str:
    """Executa o pipeline pesado (VAD + ECAPA + Whisper) dentro do subprocesso isolado."""
    import static_ffmpeg

    static_ffmpeg.add_paths()

    from utils.analytics import SessionAnalytics
    from utils.merge_audios import merge_logs_from_folder
    from utils.speaker_identifier import (
        identify_speaker,
        load_character_profiles,
        load_speaker_model,
        warmup_session_profiles,
    )
    from utils.transcriber import load_whisper_model, transcribe_chunk
    from utils.utils import format_timestamp
    from utils.vad_segmenter import load_silero_vad_model, segment_audio_with_vad
    from utils.youtube_downloader import download_youtube_audio

    output_root = Path(output_dir)
    transcriptions_folder = output_root / "transcriptions"
    analytics_folder = output_root / "analytics"
    transcriptions_folder.mkdir(parents=True, exist_ok=True)
    analytics_folder.mkdir(parents=True, exist_ok=True)

    initial_prompt = ""
    if os.path.exists(initial_prompt_path):
        with open(initial_prompt_path, "r", encoding="utf-8") as f:
            initial_prompt = f.read().strip()

    if _is_url(audio_source):
        download_dir = output_root / "raw_audio"
        download_dir.mkdir(parents=True, exist_ok=True)
        session_audio_path = download_youtube_audio(audio_source, str(download_dir))
    else:
        if not os.path.exists(audio_source):
            raise FileNotFoundError(f"Arquivo de audio nao encontrado: {audio_source}")
        session_audio_path = audio_source

    final_transcript_path = str(transcriptions_folder / f"{session_id}.txt")

    vad_model, get_speech_timestamps = load_silero_vad_model()
    whisper_model = load_whisper_model(whisper_model_name)

    audio, speech_timestamps = segment_audio_with_vad(
        session_audio_path, vad_model, get_speech_timestamps
    )
    if not speech_timestamps:
        raise RuntimeError("Nenhuma fala detectada no audio fornecido.")

    use_samples = os.path.isdir(samples_dir) and any(
        f.endswith((".wav", ".ogg", ".flac", ".mp3")) for f in os.listdir(samples_dir)
    )
    speaker_model = load_speaker_model()
    character_profiles = load_character_profiles(
        speaker_model, samples_dir, use_samples=use_samples
    )
    character_profiles = warmup_session_profiles(
        audio=audio,
        speech_timestamps=speech_timestamps,
        speaker_model=speaker_model,
        character_profiles=character_profiles,
        max_speakers=max_speakers,
    )

    analytics = SessionAnalytics(
        samples_folder=samples_dir, output_folder=str(analytics_folder)
    )
    analytics.inspect_samples(character_profiles)

    for i, ts in enumerate(speech_timestamps):
        start_ms = ts["start"] / 16
        end_ms = ts["end"] / 16
        speech_chunk = audio[start_ms:end_ms]

        speaker_name = identify_speaker(
            speech_chunk,
            speaker_model,
            character_profiles,
            max_speakers=max_speakers,
            analytics=analytics,
            chunk_index=i + 1,
            start_ms=start_ms,
            end_ms=end_ms,
        )
        if speaker_name == "ignored":
            continue

        chunk_entries = transcribe_chunk(
            speech_chunk, start_ms, speaker_name, whisper_model, initial_prompt
        )
        if chunk_entries:
            log_filename = transcriptions_folder / f"{speaker_name}_log.txt"
            with open(log_filename, "a", encoding="utf-8") as log_file:
                for entry in chunk_entries:
                    start_time = format_timestamp(entry["start"])
                    log_file.write(
                        f"[{start_time}] {entry['speaker']}: {entry['text']}\n"
                    )

    analytics.save_reports(str(analytics_folder), character_profiles)
    merge_logs_from_folder(str(transcriptions_folder), final_transcript_path)
    return final_transcript_path


def ingest_audio(state: CampaignState) -> dict[str, Any]:
    """No deterministico: gera ou reaproveita a transcricao em subprocesso isolado."""
    existing_path = state.get("existing_transcript_path")
    if existing_path:
        if not os.path.exists(existing_path):
            raise FileNotFoundError(
                f"Transcricao existente nao encontrada: {existing_path}"
            )
        print(f"[ingest_audio] Reaproveitando transcricao existente: {existing_path}")
        return {"transcript_path": existing_path}

    session_output_dir = str(Path(state["output_dir"]) / state["session_id"])
    expected_transcript_path = str(
        Path(session_output_dir) / "transcriptions" / f"{state['session_id']}.txt"
    )

    cmd = [
        sys.executable,
        "-m",
        "agentic.nodes.ingest_audio",
        "--audio-source",
        state["audio_source"],
        "--samples-dir",
        state["samples_dir"],
        "--output-dir",
        session_output_dir,
        "--session-id",
        state["session_id"],
    ]

    print("[ingest_audio] Iniciando subprocesso isolado de audio/transcricao...")
    subprocess.run(cmd, check=True)
    print("[ingest_audio] Subprocesso encerrado — VRAM 100% liberada.")

    if not os.path.exists(expected_transcript_path):
        raise FileNotFoundError(
            f"O subprocesso terminou mas nao gerou a transcricao esperada: {expected_transcript_path}"
        )

    return {"transcript_path": expected_transcript_path}


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Worker isolado de transcricao (libera 100% da VRAM ao encerrar)."
    )
    parser.add_argument("--audio-source", required=True)
    parser.add_argument("--samples-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--session-id", required=True)
    args = parser.parse_args()

    _run_audio_pipeline_worker(
        audio_source=args.audio_source,
        samples_dir=args.samples_dir,
        output_dir=args.output_dir,
        session_id=args.session_id,
    )


if __name__ == "__main__":
    _main()
