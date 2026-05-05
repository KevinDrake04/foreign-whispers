"""Duration-aware alignment data model and decision logic.

This module is the core of the ``foreign_whispers`` library.  It answers the
central question of the dubbing pipeline: *how do we fit a target-language
translation into the same time window as the original source-language speech?*

The module provides:

- ``SegmentMetrics`` — measures the timing mismatch for each segment.
- ``decide_action`` — per-segment policy that chooses accept / stretch / shift / retry / fail.
- ``global_align`` — greedy left-to-right pass that schedules all segments
  on a shared timeline, tracking cumulative drift from gap shifts.
- ``global_align_dp`` — beam-search scheduler that considers mild-stretch vs
  gap-shift trade-offs globally (often lower drift than greedy).

No external dependencies — stdlib only.
"""
import dataclasses
import re
import unicodedata
from enum import Enum


def _count_syllables(text: str) -> int:
    """Count syllables in target-language text via vowel-cluster counting.

    Designed for Romance languages (Spanish, French, Italian, Portuguese).
    Strips accents then counts contiguous vowel runs. Each run = one syllable.
    Returns at least 1 for any non-empty text so the rate never divides by zero.
    """
    # Normalise: decompose accented chars, keep only ASCII letters + spaces
    nfkd = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(c for c in nfkd if not unicodedata.combining(c))
    clusters = re.findall(r"[aeiou]+", ascii_text)
    return max(1, len(clusters))


def _normalize_ws(text: str) -> str:
    """Collapse whitespace to single spaces."""
    return " ".join(text.split())


def _count_syllables_rough(text: str) -> int:
    """Rough syllable count for Spanish / English (vowel + ``y`` clusters).

    Same spirit as :func:`_count_syllables`, but treats ``y`` as a vowel so
    English-like tokens behave a bit better. Empty input yields 0 syllables.
    """
    normalized = _normalize_ws(text.strip())
    if not normalized:
        return 0
    nfkd = unicodedata.normalize("NFKD", normalized.lower())
    ascii_text = "".join(c for c in nfkd if not unicodedata.combining(c))
    clusters = re.findall(r"[aeiouy]+", ascii_text)
    return max(1, len(clusters))


_PAUSE_COMMA_S = 0.12  # comma / semicolon / colon
_PAUSE_SENTENCE_S = 0.28  # period / question / exclamation
_SYLLABLE_RATE_ESTIMATE = 4.5  # Romance-ish TTS pacing (matches legacy thresholds / tests)
_MIN_UTTERANCE_S = 0.55
_MAX_SEGMENT_ESTIMATE_S = 120.0


def _punctuation_pause_s(text: str) -> float:
    """Approximate extra silence (seconds) implied by punctuation."""
    pause = 0.0
    for ch in text:
        if ch in ",;:":
            pause += _PAUSE_COMMA_S
        elif ch in ".!?":
            pause += _PAUSE_SENTENCE_S
    return pause


def _estimate_duration(text: str) -> float:
    """Estimate spoken TTS duration in seconds.

    Lightweight rule-based model:

    - Normalize whitespace; empty → ``0.0``.
    - Rough syllables (:func:`_count_syllables_rough`) ÷ ~4.5 s⁻¹ — speaking rate.
    - Add :func:`_punctuation_pause_s` for commas vs sentence endings (Spanish ``¿?``
      characters still contribute via ``?``).
    - Floors very short clips (~0.55 s) and caps absurd lengths.

    Word count is not added as a separate linear term so behaviour stays aligned with
    existing alignment thresholds; lexical length is already reflected in syllable clusters.
    """
    normalized = _normalize_ws(text.strip())
    if not normalized:
        return 0.0

    syllables = _count_syllables_rough(normalized)
    speech_s = syllables / _SYLLABLE_RATE_ESTIMATE + _punctuation_pause_s(normalized)
    speech_s = max(speech_s, _MIN_UTTERANCE_S)
    return min(speech_s, _MAX_SEGMENT_ESTIMATE_S)


@dataclasses.dataclass
class SegmentMetrics:
    """Timing measurements for one source/target transcript segment pair.

    For each segment we know the original source-language duration (from Whisper
    timestamps) and the translated target-language text.  The question is:
    *will the target-language TTS audio fit inside the source time window?*

    We estimate the TTS duration using a syllable-rate heuristic
    (~4.5 syllables/second for Romance languages) and derive three key numbers:

    Attributes:
        index: Zero-based segment position in the transcript.
        source_start: Source-language segment start time (seconds).
        source_end: Source-language segment end time (seconds).
        source_duration_s: ``source_end - source_start``.
        source_text: Original source-language text.
        translated_text: Target-language translation.
        src_char_count: Character count of the source text.
        tgt_char_count: Character count of the target text.
        predicted_tts_s: Estimated TTS duration from :func:`_estimate_duration`
            (syllables, words, punctuation pauses; floor/capped).
        predicted_stretch: Ratio ``predicted_tts_s / source_duration_s``.
            A value of 1.3 means the target-language audio is predicted to be
            30% longer than the available window.
        overflow_s: How many seconds the target-language audio exceeds the
            window (zero when it fits).
    """
    index:             int
    source_start:      float
    source_end:        float
    source_duration_s: float
    source_text:       str
    translated_text:   str
    src_char_count:    int
    tgt_char_count:    int
    predicted_tts_s:   float = dataclasses.field(init=False)
    predicted_stretch: float = dataclasses.field(init=False)
    overflow_s:        float = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        self.predicted_tts_s = _estimate_duration(self.translated_text)
        self.predicted_stretch = (
            self.predicted_tts_s / self.source_duration_s
            if self.source_duration_s > 0 else 1.0
        )
        self.overflow_s = max(0.0, self.predicted_tts_s - self.source_duration_s)


class AlignAction(str, Enum):
    """Decision outcomes for the per-segment alignment policy.

    Each segment gets exactly one action based on its ``predicted_stretch``:

    - ``ACCEPT`` — fits within 10% of the original duration, no change needed.
    - ``MILD_STRETCH`` — 10–40% over; apply pyrubberband time-stretch.
    - ``GAP_SHIFT`` — 40–80% over but adjacent silence can absorb the overflow.
    - ``REQUEST_SHORTER`` — 80–150% over; needs a shorter translation (P8).
    - ``FAIL`` — >150% over; no fix available, log and fall back to silence.
    """
    ACCEPT          = "accept"
    MILD_STRETCH    = "mild_stretch"
    GAP_SHIFT       = "gap_shift"
    REQUEST_SHORTER = "request_shorter"
    FAIL            = "fail"


@dataclasses.dataclass
class AlignedSegment:
    """A segment with its scheduled position on the global timeline.

    Produced by ``global_align``.  The ``scheduled_start`` and
    ``scheduled_end`` incorporate cumulative drift from earlier gap shifts,
    so they may differ from the original Whisper timestamps.

    Attributes:
        index: Segment position (matches ``SegmentMetrics.index``).
        original_start: Whisper start time (seconds).
        original_end: Whisper end time (seconds).
        scheduled_start: Start time after global alignment (seconds).
        scheduled_end: End time after global alignment (seconds).
        text: Target-language translated text for this segment.
        action: The ``AlignAction`` chosen by ``decide_action``.
        gap_shift_s: Seconds borrowed from adjacent silence (0.0 if none).
        stretch_factor: Speed factor for pyrubberband (1.0 = no stretch).
    """
    index:           int
    original_start:  float
    original_end:    float
    scheduled_start: float
    scheduled_end:   float
    text:            str
    action:          AlignAction
    gap_shift_s:     float = 0.0
    stretch_factor:  float = 1.0


def decide_action(m: SegmentMetrics, available_gap_s: float = 0.0) -> AlignAction:
    """Choose the alignment action for a single segment.

    Maps the predicted stretch factor to one of five actions using fixed
    thresholds.  ``GAP_SHIFT`` additionally requires that enough silence
    follows the segment to absorb the overflow.

    Thresholds::

        predicted_stretch   Action            Condition
        ─────────────────   ────────────────  ─────────────────────────
        <= 1.1              ACCEPT            fits naturally
        1.1 – 1.4          MILD_STRETCH      pyrubberband safe range
        1.4 – 1.8          GAP_SHIFT         only if gap >= overflow
        1.8 – 2.5          REQUEST_SHORTER   needs shorter translation
        > 2.5              FAIL              unfixable

    Args:
        m: Timing metrics for one segment.
        available_gap_s: Silence duration (seconds) after this segment,
            from VAD.  Defaults to 0.0 (no gap available).

    Returns:
        The ``AlignAction`` to apply.
    """
    sf = m.predicted_stretch
    if sf <= 1.1:
        return AlignAction.ACCEPT
    if sf <= 1.4:
        return AlignAction.MILD_STRETCH
    if sf <= 1.8 and available_gap_s >= m.overflow_s:
        return AlignAction.GAP_SHIFT
    if sf <= 2.5:
        return AlignAction.REQUEST_SHORTER
    return AlignAction.FAIL


def compute_segment_metrics(
    en_transcript: dict,
    es_transcript: dict,
) -> list[SegmentMetrics]:
    """Pair source and target segments and compute per-segment timing metrics.

    Zips the ``"segments"`` lists from both transcripts positionally
    (segment 0 ↔ segment 0, etc.) and builds a ``SegmentMetrics`` for each
    pair.  The source segment provides the time window; the target segment
    provides the text whose TTS duration we need to predict.

    Args:
        en_transcript: Source-language Whisper output dict with
            ``{"segments": [{"start", "end", "text"}, ...]}``.
        es_transcript: Target-language translation dict with the same structure.

    Returns:
        List of ``SegmentMetrics``, one per paired segment.  If the transcripts
        have different lengths, the shorter one determines the output length.
    """
    metrics = []
    for i, (en_seg, es_seg) in enumerate(
        zip(en_transcript.get("segments", []), es_transcript.get("segments", []))
    ):
        src_text = en_seg["text"].strip()
        tgt_text = es_seg["text"].strip()
        metrics.append(SegmentMetrics(
            index             = i,
            source_start      = en_seg["start"],
            source_end        = en_seg["end"],
            source_duration_s = en_seg["end"] - en_seg["start"],
            source_text       = src_text,
            translated_text   = tgt_text,
            src_char_count    = len(src_text),
            tgt_char_count    = len(tgt_text),
        ))
    return metrics


def _silence_after_segment(silence_regions: list[dict], end_s: float) -> float:
    """Return duration (seconds) of the first labelled silence region at/after *end_s*."""
    for r in silence_regions:
        if r.get("label") == "silence" and r["start_s"] >= end_s - 0.1:
            return r["end_s"] - r["start_s"]
    return 0.0


def global_align(
    metrics:         list[SegmentMetrics],
    silence_regions: list[dict],
    max_stretch:     float = 1.4,
) -> list[AlignedSegment]:
    """Greedy left-to-right global alignment of dubbed segments.

    Segments are timed independently by ``decide_action`` (P7), but they are
    sequential — if segment 5 borrows 0.3s from a silence gap, every segment
    after it shifts by 0.3s.  This function tracks that cumulative drift.

    Algorithm (single pass, O(n)):

    1. For each segment, call ``decide_action(m, available_gap_s)`` where
       *available_gap_s* comes from VAD silence regions after this segment.
    2. Based on the action:

       - ``GAP_SHIFT`` — the segment expands into the silence after it
         (``gap_shift = overflow_s``).
       - ``MILD_STRETCH`` — time-stretch capped at *max_stretch* (default 1.4x).
       - ``ACCEPT``, ``REQUEST_SHORTER``, ``FAIL`` — no modification.

    3. Schedule the segment with cumulative drift applied::

           scheduled_start = original_start + cumulative_drift
           scheduled_end   = scheduled_start + original_duration + gap_shift

    4. Every ``gap_shift`` adds to *cumulative_drift*, pushing all subsequent
       segments forward.

    Limitations:

    - **Greedy** — never looks ahead.  If segment 10 has a huge overflow and
      segment 9 has a large silence gap, it will not save that gap for
      segment 10.
    - **No backtracking** — once a decision is made, it is final.
    - A dynamic-programming or constraint-solver approach would produce
      better schedules, but this is the baseline to start from.

    Args:
        metrics: Per-segment timing metrics from ``compute_segment_metrics``.
        silence_regions: VAD output — list of ``{"start_s", "end_s", "label"}``
            dicts.  Pass ``[]`` if VAD is unavailable (gap_shift disabled).
        max_stretch: Upper bound for ``MILD_STRETCH`` speed factor.

    Returns:
        One ``AlignedSegment`` per input metric, in order.
    """
    aligned, cumulative_drift = [], 0.0

    for m in metrics:
        action    = decide_action(
            m,
            available_gap_s=_silence_after_segment(silence_regions, m.source_end),
        )
        gap_shift = 0.0
        stretch   = 1.0

        if action == AlignAction.GAP_SHIFT:
            gap_shift = m.overflow_s
        elif action == AlignAction.MILD_STRETCH:
            stretch = min(m.predicted_stretch, max_stretch)
        # ACCEPT, REQUEST_SHORTER, FAIL → stretch stays at 1.0

        sched_start = m.source_start + cumulative_drift
        sched_end   = sched_start + m.source_duration_s + gap_shift

        aligned.append(AlignedSegment(
            index           = m.index,
            original_start  = m.source_start,
            original_end    = m.source_end,
            scheduled_start = sched_start,
            scheduled_end   = sched_end,
            text            = m.translated_text,
            action          = action,
            gap_shift_s     = gap_shift,
            stretch_factor  = stretch,
        ))

        cumulative_drift += gap_shift

    return aligned


# ----- Beam-search global alignment (Notebook 5 — Task 3) -------------------------------

_BEAM_WIDTH_DEFAULT = 40

# Cost shaping (deterministic tie-break via sort keys elsewhere).
_OVERLAP_COST_PER_S = 8_000.0
_GAP_SHIFT_COST_PER_S = 14.0
_SEVERE_STRETCH_COST = 250.0  # stretch_factor strictly above max_stretch (policy ceiling)
_STRETCH_QUAD_WEIGHT = 22.0
_RETRY_COST = 95.0
_FAIL_COST = 240.0
_ACCEPT_BAD_FIT_COST = 55.0  # ACCEPT while predicted stretch clearly needs help


def _enumerate_candidates(
    m: SegmentMetrics,
    silence_regions: list[dict],
    max_stretch: float,
) -> list[tuple[AlignAction, float, float]]:
    """Small discrete set of per-segment alignment choices for beam expansion."""
    gap_avail = _silence_after_segment(silence_regions, m.source_end)
    sf = m.predicted_stretch
    primary = decide_action(m, available_gap_s=gap_avail)

    choices: list[tuple[AlignAction, float, float]] = []
    seen: set[tuple[str, float, float]] = set()

    def push(action: AlignAction, gs: float, stretch: float) -> None:
        key = (action.value, round(gs, 9), round(stretch, 9))
        if key in seen:
            return
        seen.add(key)
        choices.append((action, gs, stretch))

    # Encode greedy primary outcome first (deterministic preference on ties).
    if primary == AlignAction.ACCEPT:
        push(AlignAction.ACCEPT, 0.0, 1.0)
    elif primary == AlignAction.MILD_STRETCH:
        push(AlignAction.MILD_STRETCH, 0.0, min(sf, max_stretch))
    elif primary == AlignAction.GAP_SHIFT:
        push(AlignAction.GAP_SHIFT, m.overflow_s, 1.0)
    elif primary == AlignAction.REQUEST_SHORTER:
        push(AlignAction.REQUEST_SHORTER, 0.0, 1.0)
    else:
        push(AlignAction.FAIL, 0.0, 1.0)

    # Lookahead alternatives: mild stretch vs gap shift when both are feasible.
    if 1.05 < sf <= 1.8 and gap_avail >= m.overflow_s:
        push(AlignAction.GAP_SHIFT, m.overflow_s, 1.0)
        push(AlignAction.MILD_STRETCH, 0.0, min(sf, max_stretch))
    elif sf > 1.05:
        push(AlignAction.MILD_STRETCH, 0.0, min(sf, max_stretch))

    push(AlignAction.ACCEPT, 0.0, 1.0)

    if sf > 1.35:
        push(AlignAction.REQUEST_SHORTER, 0.0, 1.0)

    if sf > 2.45:
        push(AlignAction.FAIL, 0.0, 1.0)

    return choices


def _step_cost(
    m: SegmentMetrics,
    action: AlignAction,
    gap_shift_s: float,
    stretch_factor: float,
    *,
    overlap_s: float,
    max_stretch: float,
) -> float:
    """Penalty for one segment placement given overlap with the previous scheduled tail."""
    cost = _OVERLAP_COST_PER_S * overlap_s
    cost += _GAP_SHIFT_COST_PER_S * gap_shift_s

    if stretch_factor > max_stretch + 1e-12:
        cost += _SEVERE_STRETCH_COST

    if stretch_factor > 1.0:
        cost += _STRETCH_QUAD_WEIGHT * (stretch_factor - 1.0) ** 2

    if action == AlignAction.REQUEST_SHORTER:
        cost += _RETRY_COST * max(0.0, m.predicted_stretch - 1.5)
    elif action == AlignAction.FAIL:
        cost += _FAIL_COST

    if action == AlignAction.ACCEPT and m.predicted_stretch > 1.12:
        cost += _ACCEPT_BAD_FIT_COST * (m.predicted_stretch - 1.1)

    return cost


@dataclasses.dataclass(frozen=True)
class _BeamState:
    cumulative_drift_s: float
    prev_sched_end: float
    total_cost: float
    trail: tuple[AlignedSegment, ...]


def global_align_dp(
    metrics: list[SegmentMetrics],
    silence_regions: list[dict],
    max_stretch: float = 1.4,
    *,
    beam_width: int = _BEAM_WIDTH_DEFAULT,
) -> list[AlignedSegment]:
    """Global alignment via deterministic beam search over segment decisions.

    Explores combinations of gap-shifts (timeline extension + drift) and
    capped mild stretches that greedy evaluates independently per segment.
    Strong overlap penalties keep schedules feasible when silence borrowing
    pushes neighbouring windows together.

    Args:
        metrics: Per-segment metrics from :func:`compute_segment_metrics`.
        silence_regions: VAD silence intervals (same convention as :func:`global_align`).
        max_stretch: Upper bound on mild stretch factor (same default as greedy).
        beam_width: Number of surviving hypotheses after each segment (default 40).

    Returns:
        One :class:`AlignedSegment` per metric, ordered by index — same contract
        as :func:`global_align`.
    """
    if not metrics:
        return []
    if beam_width < 1:
        beam_width = _BEAM_WIDTH_DEFAULT

    beams: list[_BeamState] = [
        _BeamState(
            cumulative_drift_s=0.0,
            prev_sched_end=-1e30,
            total_cost=0.0,
            trail=(),
        )
    ]

    for m in metrics:
        expanded: list[_BeamState] = []
        for st in beams:
            sched_start_base = m.source_start + st.cumulative_drift_s
            overlap_s = max(0.0, st.prev_sched_end - sched_start_base)

            for action, gap_shift_s, stretch_factor in _enumerate_candidates(
                m, silence_regions, max_stretch
            ):
                sched_start = sched_start_base
                sched_end = sched_start + m.source_duration_s + gap_shift_s
                delta_cost = _step_cost(
                    m,
                    action,
                    gap_shift_s,
                    stretch_factor,
                    overlap_s=overlap_s,
                    max_stretch=max_stretch,
                )
                seg = AlignedSegment(
                    index=m.index,
                    original_start=m.source_start,
                    original_end=m.source_end,
                    scheduled_start=sched_start,
                    scheduled_end=sched_end,
                    text=m.translated_text,
                    action=action,
                    gap_shift_s=gap_shift_s,
                    stretch_factor=stretch_factor,
                )
                new_drift = st.cumulative_drift_s + gap_shift_s
                expanded.append(
                    _BeamState(
                        cumulative_drift_s=new_drift,
                        prev_sched_end=sched_end,
                        total_cost=st.total_cost + delta_cost,
                        trail=st.trail + (seg,),
                    )
                )

        merged: dict[tuple[float, float], _BeamState] = {}
        for st in expanded:
            key = (round(st.cumulative_drift_s, 5), round(st.prev_sched_end, 5))
            prev = merged.get(key)
            if prev is None or st.total_cost < prev.total_cost:
                merged[key] = st

        beams = sorted(
            merged.values(),
            key=lambda s: (s.total_cost, s.cumulative_drift_s, s.prev_sched_end),
        )[:beam_width]

    best = min(beams, key=lambda s: (s.total_cost, s.cumulative_drift_s, s.prev_sched_end))
    return list(best.trail)


def _alignment_summary(aligned: list[AlignedSegment]) -> tuple[float, int, int]:
    """Total end drift (cf. evaluation), severe stretch count, overlap count."""
    if not aligned:
        return (0.0, 0, 0)
    drift = aligned[-1].scheduled_end - aligned[-1].original_end
    severe = sum(1 for a in aligned if a.stretch_factor > 1.4)
    overlaps = sum(
        1
        for i in range(len(aligned) - 1)
        if aligned[i].scheduled_end > aligned[i + 1].scheduled_start + 1e-6
    )
    return (drift, severe, overlaps)


if __name__ == "__main__":
    # Synthetic scenario: segment 0 is GAP_SHIFT-eligible but mild stretch avoids drift;
    # greedy borrows silence by policy; beam search prefers mild stretch → lower drift.
    _silence_demo = [{"start_s": 3.0, "end_s": 12.0, "label": "silence"}]
    _metrics_demo = [
        SegmentMetrics(
            index=0,
            source_start=0.0,
            source_end=3.0,
            source_duration_s=3.0,
            source_text="x",
            translated_text="ba" * 21,
            src_char_count=1,
            tgt_char_count=42,
        ),
        SegmentMetrics(
            index=1,
            source_start=10.0,
            source_end=13.0,
            source_duration_s=3.0,
            source_text="y",
            translated_text="hola mundo",
            src_char_count=1,
            tgt_char_count=10,
        ),
    ]
    _g = global_align(_metrics_demo, _silence_demo)
    _d = global_align_dp(_metrics_demo, _silence_demo)
    print("Synthetic alignment comparison (Notebook 5 demo)")
    print("  greedy total drift / severe stretch / overlaps:", _alignment_summary(_g))
    print("  dp     total drift / severe stretch / overlaps:", _alignment_summary(_d))
