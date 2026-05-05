"""HTTP-agnostic service wrapping TTS engine functions.

Segments with a ``speaker`` field may use reference WAVs resolved under
``settings.speakers_dir`` via :mod:`foreign_whispers.voice_resolution`.
Otherwise synthesis uses the configured engine default voice.
"""

import json
import pathlib
from pathlib import Path, PurePosixPath
from typing import Any

from api.src.core.config import settings
from api.src.services.tts_engine import text_file_to_speech as tts_text_file_to_speech
from foreign_whispers.voice_resolution import resolve_speaker_wav


class SpeakerWavResolutionError(ValueError):
    """Raised when ``speaker_wav`` cannot be resolved to an existing reference WAV."""


def _resolve_api_speaker_wav_param(
    speakers_root: Path,
    transcript_language: str,
    raw: str,
) -> str:
    """Turn API ``speaker_wav`` query text into a POSIX path relative to *speakers_root*.

    Accepts either a speaker label (``SPEAKER_00``) or a repo-relative WAV path
    (``es/default.wav``). Rejects ``..``, absolute paths, and non-``.wav`` targets.
    """
    s = raw.strip()
    if not s:
        raise SpeakerWavResolutionError("speaker_wav must not be empty")

    lang_sub = transcript_language.strip().split("-", 1)[0]
    root = speakers_root.resolve()

    path_like = "/" in s or "\\" in s or s.lower().endswith(".wav")
    if path_like:
        rel_pp = PurePosixPath(s.replace("\\", "/"))
        if rel_pp.is_absolute():
            raise SpeakerWavResolutionError("speaker_wav must be a relative path")
        if ".." in rel_pp.parts:
            raise SpeakerWavResolutionError("Invalid speaker_wav path")
        candidate = (root / Path(*rel_pp.parts)).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            raise SpeakerWavResolutionError("speaker_wav escapes speakers directory") from None
        if candidate.suffix.lower() != ".wav":
            raise SpeakerWavResolutionError("speaker_wav must reference a .wav file")
        if not candidate.is_file():
            raise SpeakerWavResolutionError(f"Speaker WAV not found: {s}")
        rel = PurePosixPath(*candidate.relative_to(root).parts)
        return str(rel)

    resolved = resolve_speaker_wav(root, lang_sub, s)
    if resolved is None:
        raise SpeakerWavResolutionError(
            f"No speaker reference WAV found for {s!r} under language {lang_sub!r}"
        )
    return resolved


def validate_api_speaker_wav_for_request(
    speakers_root: Path,
    transcript_path: Path,
    speaker_wav: str | None,
) -> None:
    """Validate ``speaker_wav`` query text the same way as synthesis would.

    Call this before serving a cached WAV so bad parameters cannot bypass checks.
    Raises :exc:`SpeakerWavResolutionError` on failure.
    """
    sw = speaker_wav.strip() if isinstance(speaker_wav, str) else ""
    if not sw:
        return
    if not transcript_path.is_file():
        raise SpeakerWavResolutionError(
            f"Translated transcript not found: {transcript_path.name}"
        )
    with open(transcript_path, encoding="utf-8") as f:
        es_transcript = json.load(f)
    lang = es_transcript.get("language") or "es"
    lang_sub = lang.split("-", 1)[0] if isinstance(lang, str) else "es"
    _resolve_api_speaker_wav_param(speakers_root, lang_sub, sw)


class TTSService:
    """Thin wrapper around the TTS pipeline.

    Accepts *ui_dir* and a pre-loaded *tts_engine* via constructor injection.

    Per-speaker voices are applied inside :func:`tts_engine.text_file_to_speech`
    when segments carry ``speaker`` labels.
    """

    def __init__(self, ui_dir: Path, tts_engine: Any) -> None:
        self.ui_dir = ui_dir
        self.tts_engine = tts_engine

    def text_file_to_speech(
        self,
        source_path: str,
        output_path: str,
        *,
        alignment: bool | None = None,
        speaker_wav: str | None = None,
        speaker_voice_map: dict[str, str | None] | None = None,
    ) -> dict[str, Any]:
        """Generate time-aligned TTS audio from a translated JSON transcript.

        Returns a small debug dict for the HTTP layer (empty if the engine returns nothing).

        *speaker_wav* is optional HTTP query text resolved against ``settings.speakers_dir``.
        If set, it overrides *speaker_voice_map* and uses one voice for every segment.
        *speaker_voice_map* is built by the HTTP layer from diarized segment labels.
        Raises :exc:`SpeakerWavResolutionError` if validation fails (caller maps to HTTP 400).
        """
        kwargs: dict[str, Any] = {}
        if alignment is not None:
            kwargs["alignment"] = alignment

        sw = speaker_wav.strip() if isinstance(speaker_wav, str) else None
        if sw:
            with open(source_path, encoding="utf-8") as f:
                es_transcript = json.load(f)
            lang = es_transcript.get("language") or "es"
            lang_sub = lang.split("-", 1)[0] if isinstance(lang, str) else "es"
            kwargs["speaker_wav_override"] = _resolve_api_speaker_wav_param(
                settings.speakers_dir, lang_sub, sw
            )
        elif speaker_voice_map is not None:
            kwargs["speaker_voice_map"] = speaker_voice_map

        result = tts_text_file_to_speech(
            source_path, output_path, self.tts_engine, **kwargs
        )
        return result if isinstance(result, dict) else {}

    @staticmethod
    def title_for_video_id(video_id: str, search_dir: pathlib.Path) -> str | None:
        """Find a title by scanning *search_dir* for JSON files."""
        for f in search_dir.glob("*.json"):
            return f.stem
        return None

    def compute_alignment(
        self,
        en_transcript: dict,
        es_transcript: dict,
        silence_regions: list[dict],
        max_stretch: float = 1.4,
    ) -> list:
        """Run global alignment over EN and ES transcripts.

        Returns list[AlignedSegment].  Combines compute_segment_metrics and
        global_align into a single facade call for use by the align router.
        """
        from foreign_whispers.alignment import compute_segment_metrics, global_align
        metrics = compute_segment_metrics(en_transcript, es_transcript)
        return global_align(metrics, silence_regions, max_stretch)
