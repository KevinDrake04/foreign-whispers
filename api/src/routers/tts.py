"""POST /api/tts/{video_id} — TTS with audio-sync endpoint (issue 381)."""

import asyncio
import functools
import json

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from api.src.core.config import settings
from api.src.core.dependencies import resolve_title
from api.src.services.tts_service import (
    SpeakerWavResolutionError,
    TTSService,
    validate_api_speaker_wav_for_request,
)
from foreign_whispers.voice_resolution import resolve_speaker_voice_map

router = APIRouter(prefix="/api")


def _speaker_voice_map_from_transcript(transcript: dict) -> dict[str, str | None] | None:
    """Map each distinct segment speaker label to a speakers-dir-relative WAV path.

    Uses :func:`resolve_speaker_voice_map` so multiple diarized speakers can map to
    distinct ``libritts_*.wav`` files when present; otherwise falls back to
    :func:`resolve_speaker_wav` per label. Returns ``None`` when there are no
    ``speaker`` fields on segments.
    """
    segments = transcript.get("segments") or []
    labels: set[str] = set()
    for seg in segments:
        spk = seg.get("speaker")
        if spk is not None and str(spk).strip() != "":
            labels.add(str(spk))
    if not labels:
        return None
    lang = transcript.get("language") or "es"
    lang_sub = lang.split("-", 1)[0] if isinstance(lang, str) else "es"
    return resolve_speaker_voice_map(settings.speakers_dir, lang_sub, sorted(labels))


async def _run_in_threadpool(executor, fn, *args, **kwargs):
    """Run a sync function in the default thread pool executor."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(executor, functools.partial(fn, *args, **kwargs))


@router.post("/tts/{video_id}")
async def tts_endpoint(
    video_id: str,
    request: Request,
    config: str = Query(..., pattern=r"^c-[0-9a-f]{7}$"),
    alignment: bool = Query(False),
    speaker_wav: str | None = Query(
        None,
        description=(
            "Optional reference voice: speaker label (e.g. SPEAKER_00) or relative "
            "path under pipeline_data/speakers (e.g. es/default.wav)"
        ),
    ),
):
    """Generate TTS audio for a translated transcript.

    *config* names the cache subdirectory; *alignment* toggles temporal alignment.
    Optional *speaker_wav* selects a reference WAV for Chatterbox cloning on every segment.
    Cached responses include ``voice_mode: \"cached\"``.
    """
    trans_dir = settings.translations_dir
    audio_dir = settings.tts_audio_dir / config
    audio_dir.mkdir(parents=True, exist_ok=True)

    svc = TTSService(
        ui_dir=settings.data_dir,
        tts_engine=None,
    )

    title = resolve_title(video_id)
    if title is None:
        raise HTTPException(status_code=404, detail=f"Video {video_id} not found in index")

    source_json = trans_dir / f"{title}.json"
    if speaker_wav is not None and speaker_wav.strip():
        try:
            validate_api_speaker_wav_for_request(
                settings.speakers_dir, source_json, speaker_wav
            )
        except SpeakerWavResolutionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    wav_path = audio_dir / f"{title}.wav"

    if wav_path.exists():
        return {
            "video_id": video_id,
            "audio_path": str(wav_path),
            "config": config,
            "voice_mode": "cached",
        }

    source_path = str(trans_dir / f"{title}.json")

    # Per-speaker voices: build a map from diarized labels unless the client
    # passed an explicit query override (all segments use that one voice).
    speaker_voice_map: dict[str, str | None] | None = None
    sw = speaker_wav.strip() if isinstance(speaker_wav, str) else ""
    if not sw:
        with open(source_json, encoding="utf-8") as f:
            tr = json.load(f)
        speaker_voice_map = _speaker_voice_map_from_transcript(tr)

    try:
        summary = await _run_in_threadpool(
            None,
            svc.text_file_to_speech,
            source_path,
            str(audio_dir),
            alignment=alignment,
            speaker_wav=speaker_wav,
            speaker_voice_map=speaker_voice_map,
        )
    except SpeakerWavResolutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not isinstance(summary, dict):
        summary = {}

    return {
        "video_id": video_id,
        "audio_path": str(wav_path),
        "config": config,
        **summary,
    }


@router.get("/audio/{video_id}")
async def get_audio(
    video_id: str,
    config: str = Query(..., pattern=r"^c-[0-9a-f]{7}$"),
):
    """Stream the TTS-synthesized WAV audio."""
    title = resolve_title(video_id)
    if title is None:
        raise HTTPException(status_code=404, detail=f"Video {video_id} not found in index")

    audio_path = settings.tts_audio_dir / config / f"{title}.wav"
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")

    return FileResponse(str(audio_path), media_type="audio/wav")
