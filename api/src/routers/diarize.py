"""POST /api/diarize/{video_id} — speaker diarization + transcription merge."""

import json
import subprocess
from pathlib import Path

from fastapi import APIRouter, HTTPException

from api.src.core.config import settings
from api.src.core.dependencies import resolve_title
from api.src.schemas.diarize import DiarizeResponse, DiarizeSpeakerSegment
from api.src.services.alignment_service import AlignmentService
from foreign_whispers.diarization import assign_speakers

router = APIRouter(prefix="/api")

_alignment_service = AlignmentService(settings=settings)


def _relative_to_repo(path: Path) -> str:
    """Stable path string for JSON responses."""
    try:
        return str(path.relative_to(settings.base_dir))
    except ValueError:
        return str(path)


def _extract_wav(video_path: Path, wav_path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        str(wav_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise HTTPException(
            status_code=500,
            detail=f"ffmpeg audio extract failed: {result.stderr[:800]}",
        )


@router.post("/diarize/{video_id}", response_model=DiarizeResponse)
async def diarize_endpoint(video_id: str):
    """Extract audio, run pyannote diarization, cache results, merge speakers into transcript."""
    title = resolve_title(video_id)
    if title is None:
        raise HTTPException(status_code=404, detail=f"Video {video_id} not found in index")

    videos_dir = settings.videos_dir
    transcript_path = settings.transcriptions_dir / f"{title}.json"
    video_path = videos_dir / f"{title}.mp4"

    diar_dir = settings.diarizations_dir
    diar_dir.mkdir(parents=True, exist_ok=True)
    diar_path = diar_dir / f"{title}.json"
    audio_path = diar_dir / f"{title}.wav"

    if not video_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Video file not found — run POST /api/download first.",
        )

    if not transcript_path.exists():
        raise HTTPException(
            status_code=400,
            detail="Transcription not found — run POST /api/transcribe first.",
        )

    skipped = False
    if diar_path.exists():
        data = json.loads(diar_path.read_text())
        diar_segments = data.get("segments", [])
        speakers_list = list(data.get("speakers", []))
        skipped = True
    else:
        token = (settings.hf_token or "").strip()
        if not token:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Speaker diarization requires FW_HF_TOKEN (Hugging Face token). "
                    "Accept the pyannote model license and set the token in your environment."
                ),
            )

        _extract_wav(video_path, audio_path)
        diar_segments = _alignment_service.diarize(str(audio_path))
        if not diar_segments:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Diarization produced no segments — check FW_HF_TOKEN, pyannote.audio install, "
                    "and server logs."
                ),
            )

        speakers_list = sorted({str(s["speaker"]) for s in diar_segments})
        cache_payload = {"speakers": speakers_list, "segments": diar_segments}
        diar_path.write_text(json.dumps(cache_payload))

    transcript = json.loads(transcript_path.read_text())
    segments_in = transcript.get("segments", [])
    labeled = assign_speakers(segments_in, diar_segments)
    transcript["segments"] = labeled
    transcript_path.write_text(json.dumps(transcript))

    seg_models = [DiarizeSpeakerSegment(**s) for s in diar_segments]

    return DiarizeResponse(
        video_id=video_id,
        speakers=speakers_list,
        segments=seg_models,
        skipped=skipped,
        diarization_path=_relative_to_repo(diar_path),
        transcription_path=_relative_to_repo(transcript_path),
        num_segments=len(labeled),
        num_speakers=len(speakers_list),
        speaker_wavs={},
    )
