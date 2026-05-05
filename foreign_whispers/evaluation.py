"""Clip-level alignment quality metrics.

Extracted from notebooks/foreign_whispers_pipeline.ipynb (M8-align).
Imports from foreign_whispers.alignment — no other dependencies.

Also provides :class:`DubbingQualityScorecard` (Notebook 5 — Task 4): a lightweight,
deterministic scorecard using proxy signals only (no STT models / embeddings required).
"""
from __future__ import annotations

import dataclasses
import re
import statistics as _stats
from typing import Sequence

from foreign_whispers.alignment import (
    AlignAction,
    AlignedSegment,
    SegmentMetrics,
    decide_action,
)


def clip_evaluation_report(
    metrics: list[SegmentMetrics],
    aligned: list[AlignedSegment],
) -> dict:
    """Return a summary dict of alignment quality metrics for one clip.

    Keys:
        mean_abs_duration_error_s: Mean |predicted_tts_s - source_duration_s| per segment.
        pct_severe_stretch: % of aligned segments with stretch_factor > 1.4.
        n_gap_shifts: Number of segments resolved via gap-shift.
        n_translation_retries: Number of segments that required re-ranking.
        total_cumulative_drift_s: End-to-end drift introduced by gap-shifts.
    """
    if not metrics:
        return {
            "mean_abs_duration_error_s": 0.0,
            "pct_severe_stretch":        0.0,
            "n_gap_shifts":              0,
            "n_translation_retries":     0,
            "total_cumulative_drift_s":  0.0,
        }

    errors    = [abs(m.predicted_tts_s - m.source_duration_s) for m in metrics]
    n_severe  = sum(1 for a in aligned if a.stretch_factor > 1.4)
    n_shifted = sum(1 for a in aligned if a.action == AlignAction.GAP_SHIFT)
    n_retry   = sum(1 for m in metrics if decide_action(m) == AlignAction.REQUEST_SHORTER)
    drift     = (
        aligned[-1].scheduled_end - aligned[-1].original_end
        if aligned else 0.0
    )

    return {
        "mean_abs_duration_error_s": round(_stats.mean(errors), 3),
        "pct_severe_stretch":        round(100 * n_severe / max(len(metrics), 1), 1),
        "n_gap_shifts":              n_shifted,
        "n_translation_retries":     n_retry,
        "total_cumulative_drift_s":  round(drift, 3),
    }


# ----- Dubbing quality scorecard (Notebook 5 — Task 4) ------------------------------------

_CHARS_PER_SEC_BAND_LOW = 4.0
_CHARS_PER_SEC_BAND_HIGH = 28.0
_REL_DURATION_SEVERE = 0.35  # |dub-src|/src above this counts as severe timing error
_TIMING_REL_ERR_SCALE = 1.35  # maps mean relative duration error toward 0–1 timing score
_OVERLAP_TIMING_PENALTY = 0.14  # per overlapping neighbour pair


def _safe_div(num: float, denom: float, default: float = 0.0) -> float:
    return num / denom if denom else default


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _tokenize_simple(text: str) -> list[str]:
    """Lowercase word tokens (Latin letters incl. À-ÿ + ASCII digits)."""
    return re.findall(r"[a-zA-ZÀ-ÿ0-9]+", text.lower())


def _jaccard_score(a: str, b: str) -> float:
    """Token-set Jaccard similarity in ``[0, 1]`` (proxy only — not semantic embeddings)."""
    sa = set(_tokenize_simple(a))
    sb = set(_tokenize_simple(b))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return _safe_div(float(inter), float(union), 0.0)


def _overlap_count(aligned: Sequence[AlignedSegment]) -> int:
    n = 0
    for i in range(len(aligned) - 1):
        if aligned[i].scheduled_end > aligned[i + 1].scheduled_start + 1e-6:
            n += 1
    return n


@dataclasses.dataclass(frozen=True)
class DubbingQualityScorecard:
    """Multi-dimensional dubbing evaluation (proxy metrics, stdlib-only)."""

    overall_score: float
    timing_score: float | None
    intelligibility_score: float | None
    semantic_score: float | None
    naturalness_score: float | None
    overlap_count: int
    severe_duration_error_count: int
    notes: tuple[str, ...]


def compute_dubbing_quality_scorecard(
    metrics: list[SegmentMetrics],
    aligned: list[AlignedSegment],
    *,
    stt_roundtrip_texts: list[str] | None = None,
    weight_timing: float = 0.35,
    weight_intelligibility: float = 0.25,
    weight_semantic: float = 0.25,
    weight_naturalness: float = 0.15,
) -> DubbingQualityScorecard:
    """Build a deterministic scorecard from alignment + optional STT round-trip text.

    * **Timing** — compares each source window length (``SegmentMetrics.source_duration_s``)
      to the aligned/dub timeline slot ``scheduled_end - scheduled_start``. Penalises
      mean relative error, severe per-segment mismatches, and schedule overlaps.
    * **Intelligibility (proxy)** — if ``stt_roundtrip_texts`` is provided with one string
      per segment, scores mean token-set Jaccard vs the *expected* translation text
      from *metrics*. Otherwise left ``None`` with an explanatory note (no neutral numeric
      fabrication).
    * **Semantic fidelity (proxy)** — token-set Jaccard between ``metrics[i].translated_text``
      and the candidate segment text ``aligned[i].text`` (not embedding similarity).
    * **Naturalness (proxy)** — inverse penalty for coefficient of variation of
      ``len(text)/(segment_duration)`` (chars/sec) across segments and fraction of segments
      outside a loose chars/sec band.

    Dimensions that are ``None`` are excluded from the weighted average (weights re-normalised).

    Args:
        metrics: Segment metrics paired positionally with *aligned*.
        aligned: Scheduled segments (``.text`` is the translation actually dubbed).
        stt_roundtrip_texts: Optional per-segment ASR hypothesis on dubbed audio (same length).
        weight_*: Relative importance when combining available scalar scores.

    Raises:
        ValueError: If *metrics* and *aligned* differ in length (non-empty inputs).
    """
    notes_list: list[str] = [
        "Semantic fidelity uses token-set Jaccard vs expected translation (embedding-free proxy)."
    ]

    if not metrics or not aligned:
        notes_list.append("Empty metrics/aligned — returning zero overall with no dimension scores.")
        return DubbingQualityScorecard(
            overall_score=0.0,
            timing_score=None,
            intelligibility_score=None,
            semantic_score=None,
            naturalness_score=None,
            overlap_count=0,
            severe_duration_error_count=0,
            notes=tuple(notes_list),
        )

    if len(metrics) != len(aligned):
        raise ValueError("metrics and aligned must have the same length")

    overlap_c = _overlap_count(aligned)

    rel_errs: list[float] = []
    severe_n = 0
    for m, a in zip(metrics, aligned):
        src_d = max(m.source_duration_s, 1e-9)
        dub_d = max(a.scheduled_end - a.scheduled_start, 0.0)
        rel_e = abs(dub_d - src_d) / src_d
        rel_errs.append(rel_e)
        if rel_e > _REL_DURATION_SEVERE:
            severe_n += 1

    mean_rel = _stats.mean(rel_errs)
    timing_score = _clamp01(1.0 - mean_rel * _TIMING_REL_ERR_SCALE)
    timing_score = _clamp01(timing_score - _OVERLAP_TIMING_PENALTY * overlap_c)

    sem_scores = [
        _jaccard_score(m.translated_text, a.text) for m, a in zip(metrics, aligned)
    ]
    semantic_score = _clamp01(_stats.mean(sem_scores))

    intelligibility_score: float | None
    if stt_roundtrip_texts is None:
        intelligibility_score = None
        notes_list.append(
            "Intelligibility omitted: no STT round-trip text provided (None, not guessed)."
        )
    else:
        if len(stt_roundtrip_texts) != len(metrics):
            intelligibility_score = None
            notes_list.append(
                "Intelligibility omitted: stt_roundtrip_texts length mismatch vs metrics."
            )
        else:
            i_scores = [
                _jaccard_score(stt, m.translated_text)
                for stt, m in zip(stt_roundtrip_texts, metrics)
            ]
            intelligibility_score = _clamp01(_stats.mean(i_scores))

    rates: list[float] = []
    for a in aligned:
        dur = max(a.scheduled_end - a.scheduled_start, 1e-9)
        rates.append(len(a.text.strip()) / dur)

    if len(rates) == 1:
        r0 = rates[0]
        in_band = _CHARS_PER_SEC_BAND_LOW <= r0 <= _CHARS_PER_SEC_BAND_HIGH
        naturalness_score = 1.0 if in_band else _clamp01(1.0 - 0.25)
    else:
        mu = _stats.mean(rates)
        sigma = _stats.pstdev(rates)
        cv = _safe_div(sigma, mu, 0.0) if mu > 0 else 0.0
        out_frac = _safe_div(
            sum(1 for r in rates if r < _CHARS_PER_SEC_BAND_LOW or r > _CHARS_PER_SEC_BAND_HIGH),
            float(len(rates)),
            0.0,
        )
        naturalness_score = _clamp01(1.0 - 0.45 * min(cv, 1.5) - 0.55 * out_frac)

    parts: list[tuple[float | None, float]] = [
        (timing_score, weight_timing),
        (intelligibility_score, weight_intelligibility),
        (semantic_score, weight_semantic),
        (naturalness_score, weight_naturalness),
    ]
    active = [(s, w) for s, w in parts if s is not None]
    denom = sum(w for _, w in active)
    overall = _safe_div(sum(s * w for s, w in active), denom, 0.0) if active else 0.0

    return DubbingQualityScorecard(
        overall_score=round(_clamp01(overall), 4),
        timing_score=round(timing_score, 4) if timing_score is not None else None,
        intelligibility_score=round(intelligibility_score, 4)
        if intelligibility_score is not None
        else None,
        semantic_score=round(semantic_score, 4) if semantic_score is not None else None,
        naturalness_score=round(naturalness_score, 4) if naturalness_score is not None else None,
        overlap_count=overlap_c,
        severe_duration_error_count=severe_n,
        notes=tuple(notes_list),
    )


if __name__ == "__main__":
    # Synthetic examples: no real STT/embeddings; stable, deterministic outputs.
    from foreign_whispers.alignment import SegmentMetrics

    def _seg(
        idx: int,
        t0: float,
        t1: float,
        src: str,
        tgt: str,
    ) -> SegmentMetrics:
        return SegmentMetrics(
            index=idx,
            source_start=t0,
            source_end=t1,
            source_duration_s=t1 - t0,
            source_text=src,
            translated_text=tgt,
            src_char_count=len(src),
            tgt_char_count=len(tgt),
        )

    good_a = [
        AlignedSegment(
            0, 0.0, 2.0, 0.0, 2.0, "hola mundo bueno", AlignAction.ACCEPT, 0.0, 1.0
        ),
        AlignedSegment(
            1, 2.0, 5.0, 2.0, 5.0, "adiós amigos ya", AlignAction.ACCEPT, 0.0, 1.0
        ),
    ]
    good_m = [
        _seg(0, 0.0, 2.0, "hello there", "hola mundo bueno"),
        _seg(1, 2.0, 5.0, "bye friends now", "adiós amigos ya"),
    ]
    sc_good = compute_dubbing_quality_scorecard(good_m, good_a)
    print("Good timing / no overlaps:")
    print(" ", sc_good)

    bad_a = [
        AlignedSegment(
            0, 0.0, 2.0, 0.0, 4.5, "hola mundo bueno", AlignAction.GAP_SHIFT, 2.5, 1.0
        ),
        AlignedSegment(
            1, 2.0, 5.0, 3.8, 5.2, "xyz truncated", AlignAction.ACCEPT, 0.0, 1.0
        ),
    ]
    bad_m = [
        _seg(0, 0.0, 2.0, "hello there", "hola mundo bueno"),
        _seg(1, 2.0, 5.0, "bye friends now", "adiós amigos ya"),
    ]
    sc_bad = compute_dubbing_quality_scorecard(bad_m, bad_a)
    print("Bad timing + overlap (low timing score, high severe/overlap counts):")
    print(" ", sc_bad)

    stt = ["hola mundo bueno", "adiós amigos ya"]  # perfect match to expected → high intel
    sc_stt = compute_dubbing_quality_scorecard(good_m, good_a, stt_roundtrip_texts=stt)
    print("With STT round-trip (intelligibility populated):")
    print(" ", sc_stt)

    stt_noisy = ["hola mundo", "amigos ya"]
    sc_stt2 = compute_dubbing_quality_scorecard(good_m, good_a, stt_roundtrip_texts=stt_noisy)
    print("Noisier STT (lower intelligibility proxy):")
    print(" ", sc_stt2)
