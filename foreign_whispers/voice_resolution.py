"""Voice resolution for Chatterbox speaker cloning.

Resolves which reference WAV to use for a given target language
and optional speaker ID. Paths are relative to the speakers root
(Chatterbox mount ``/app/voices/``).
"""

from pathlib import Path, PurePosixPath


def resolve_speaker_wav(
    speakers_dir: Path,
    target_language: str,
    speaker_id: str | None = None,
) -> str | None:
    """Resolve the reference WAV path for voice cloning.

    Resolution order:
    1. ``speakers/{lang}/{speaker_id}.wav`` when *speaker_id* is set — file must exist.
       Also tries ``speakers/{lang}/{speaker_id.lower()}.wav`` when that differs
       (e.g. ``SPEAKER_00`` → ``speaker_00.wav``).
    2. ``speakers/{lang}/default.wav``
    3. ``speakers/default.wav``
    4. ``None`` if none of the above exist.

    Returns:
        POSIX-style relative path (forward slashes), e.g. ``\"es/default.wav\"``.
    """
    root = Path(speakers_dir)
    lang = target_language.strip()

    sid = speaker_id.strip() if isinstance(speaker_id, str) else None
    if sid:
        names_to_try = [f"{sid}.wav"]
        low = f"{sid.lower()}.wav"
        if low not in names_to_try:
            names_to_try.append(low)
        for fname in names_to_try:
            candidate = root / lang / fname
            if candidate.is_file():
                return str(PurePosixPath(lang, fname))

    lang_default = root / lang / "default.wav"
    if lang_default.is_file():
        return str(PurePosixPath(lang, "default.wav"))

    global_default = root / "default.wav"
    if global_default.is_file():
        return "default.wav"

    return None


def resolve_speaker_voice_map(
    speakers_dir: Path,
    target_language: str,
    speakers: list[str] | set[str] | tuple[str, ...],
) -> dict[str, str | None]:
    """Map each diarized speaker label to a distinct reference WAV when possible.

    If ``{lang}/libritts_*.wav`` files exist, they are sorted by filename and
    assigned to *speakers* in sorted label order, one-to-one, cycling with
    ``i % n`` when there are more speakers than files.

    Otherwise each label is resolved with :func:`resolve_speaker_wav` (per-speaker
    file, then language default, then global default, or ``None``).

    Returns:
        Map from speaker label to POSIX path relative to *speakers_dir*, or
        empty dict if *speakers* is empty after normalizing.
    """
    root = Path(speakers_dir)
    lang = target_language.strip()
    labels = sorted({str(s).strip() for s in speakers if str(s).strip()})
    if not labels:
        return {}

    lang_dir = root / lang
    libritts = sorted(
        (p for p in lang_dir.glob("libritts_*.wav") if p.is_file()),
        key=lambda p: p.name,
    )
    if libritts:
        n = len(libritts)
        root_res = root.resolve()
        out: dict[str, str | None] = {}
        for i, label in enumerate(labels):
            rel = libritts[i % n].resolve().relative_to(root_res)
            out[label] = str(PurePosixPath(*rel.parts))
        return out

    return {lbl: resolve_speaker_wav(root, lang, lbl) for lbl in labels}
