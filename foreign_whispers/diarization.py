"""Speaker diarization using pyannote.audio.

Extracted from notebooks/foreign_whispers_pipeline.ipynb (M2-align).

Optional dependency: pyannote.audio
    pip install pyannote.audio
Requires accepting the pyannote/speaker-diarization-3.1 licence on HuggingFace
and providing an HF token.  Returns empty list with a warning if the dep is
absent or the token is missing.
"""
import inspect
import logging

logger = logging.getLogger(__name__)


def _allow_pyannote_torch_safe_globals() -> None:
    """Register classes PyTorch 2.6+ must allow when loading pyannote checkpoints.

    ``torch.load(..., weights_only=True)`` (the default since 2.6) only unpickles
    explicitly trusted types. Pyannote bundles task metadata (``Specifications``,
    ``Problem``, etc.) in checkpoints — allowlist those classes in bulk instead of
    one-by-one. Safe for environments without pyannote: failures are ignored.
    """
    try:
        import torch
        from torch.torch_version import TorchVersion

        safe: list[type] = [TorchVersion]
        import pyannote.audio.core.task as task_mod

        for _name, obj in inspect.getmembers(task_mod, inspect.isclass):
            if getattr(obj, "__module__", None) == task_mod.__name__:
                safe.append(obj)
        torch.serialization.add_safe_globals(safe)
    except Exception:
        pass


def diarize_audio(audio_path: str, hf_token: str | None = None) -> list[dict]:
    """Return speaker-labeled intervals for *audio_path*.

    Returns:
        List of ``{start_s: float, end_s: float, speaker: str}``.
        Empty list when pyannote.audio is absent, token is missing, or diarization fails.
    """
    if not hf_token:
        logger.warning("No HF token provided — diarization skipped.")
        return []

    try:
        from pyannote.audio import Pipeline
    except (ImportError, TypeError):
        logger.warning("pyannote.audio not installed — returning empty diarization.")
        return []

    _allow_pyannote_torch_safe_globals()

    try:
        pipeline    = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token,
        )
        diarization = pipeline(audio_path)
        return [
            {"start_s": turn.start, "end_s": turn.end, "speaker": speaker}
            for turn, _, speaker in diarization.itertracks(yield_label=True)
        ]
    except Exception as exc:
        logger.warning(
            "Diarization failed for %s: %s: %s",
            audio_path,
            type(exc).__name__,
            exc,
        )
        return []


# Notebook Task 1 / merge API — pure overlap logic (no pyannote required).
_DEFAULT_SPEAKER = "SPEAKER_00"


def assign_speakers(
    segments: list[dict],
    diarization: list[dict],
) -> list[dict]:
    """Assign a speaker label to each transcription segment.

    For each segment, finds the diarization interval with the greatest
    temporal overlap and copies its speaker label. If diarization is
    empty, all segments default to ``SPEAKER_00``. If every overlap is
    zero, segments also default to ``SPEAKER_00``.

    Args:
        segments: Whisper-style ``[{id, start, end, text, ...}]``.
        diarization: pyannote-style ``[{start_s, end_s, speaker}]``.

    Returns:
        New list of segment dicts, each with an added ``speaker`` key.
        Original list is not mutated.
    """
    out: list[dict] = []

    for seg in segments:
        row = dict(seg)
        if not diarization:
            row["speaker"] = _DEFAULT_SPEAKER
            out.append(row)
            continue

        t0 = float(seg.get("start", 0.0))
        t1 = float(seg.get("end", t0))

        best_ov = -1.0
        best_sp = _DEFAULT_SPEAKER
        for turn in diarization:
            d0 = float(turn.get("start_s", 0.0))
            d1 = float(turn.get("end_s", d0))
            overlap = max(0.0, min(t1, d1) - max(t0, d0))
            sp = turn.get("speaker") or _DEFAULT_SPEAKER
            # Strict ``>`` keeps the first speaker among ties (same overlap window).
            if overlap > best_ov:
                best_ov = overlap
                best_sp = sp

        if best_ov <= 0.0:
            best_sp = _DEFAULT_SPEAKER

        row["speaker"] = best_sp
        out.append(row)

    return out
