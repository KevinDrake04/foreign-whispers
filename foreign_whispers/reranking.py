"""Deterministic failure analysis and translation re-ranking stubs.

The failure analysis function uses simple threshold rules derived from
SegmentMetrics.  The translation re-ranking function is a **student assignment**
— see the docstring for inputs, outputs, and implementation guidance.
"""

import dataclasses
import logging
import re

from foreign_whispers.alignment import _estimate_duration

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class TranslationCandidate:
    """A candidate translation that fits a duration budget.

    Attributes:
        text: The translated text.
        char_count: Number of characters in *text*.
        brevity_rationale: Short explanation of what was shortened.
    """
    text: str
    char_count: int
    brevity_rationale: str = ""


@dataclasses.dataclass
class FailureAnalysis:
    """Diagnostic summary of the dominant failure mode in a clip.

    Attributes:
        failure_category: One of "duration_overflow", "cumulative_drift",
            "stretch_quality", or "ok".
        likely_root_cause: One-sentence description.
        suggested_change: Most impactful next action.
    """
    failure_category: str
    likely_root_cause: str
    suggested_change: str


def analyze_failures(report: dict) -> FailureAnalysis:
    """Classify the dominant failure mode from a clip evaluation report.

    Pure heuristic — no LLM needed.  The thresholds below match the policy
    bands defined in ``alignment.decide_action``.

    Args:
        report: Dict returned by ``clip_evaluation_report()``.  Expected keys:
            ``mean_abs_duration_error_s``, ``pct_severe_stretch``,
            ``total_cumulative_drift_s``, ``n_translation_retries``.

    Returns:
        A ``FailureAnalysis`` dataclass.
    """
    mean_err = report.get("mean_abs_duration_error_s", 0.0)
    pct_severe = report.get("pct_severe_stretch", 0.0)
    drift = abs(report.get("total_cumulative_drift_s", 0.0))
    retries = report.get("n_translation_retries", 0)

    if pct_severe > 20:
        return FailureAnalysis(
            failure_category="duration_overflow",
            likely_root_cause=(
                f"{pct_severe:.0f}% of segments exceed the 1.4x stretch threshold — "
                "translated text is consistently too long for the available time window."
            ),
            suggested_change="Implement duration-aware translation re-ranking (P8).",
        )

    if drift > 3.0:
        return FailureAnalysis(
            failure_category="cumulative_drift",
            likely_root_cause=(
                f"Total drift is {drift:.1f}s — small per-segment overflows "
                "accumulate because gaps between segments are not being reclaimed."
            ),
            suggested_change="Enable gap_shift in the global alignment optimizer (P9).",
        )

    if mean_err > 0.8:
        return FailureAnalysis(
            failure_category="stretch_quality",
            likely_root_cause=(
                f"Mean duration error is {mean_err:.2f}s — segments fit within "
                "stretch limits but the stretch distorts audio quality."
            ),
            suggested_change="Lower the mild_stretch ceiling or shorten translations.",
        )

    return FailureAnalysis(
        failure_category="ok",
        likely_root_cause="No dominant failure mode detected.",
        suggested_change="Review individual outlier segments if any remain.",
    )


# ~15 Spanish characters per second for TTS timing (assignment heuristic).
_CHARS_PER_SECOND = 15.0

# When the baseline already fits the budget, skip tiny trims unless they come from the
# phrase table alone (see ``_in_budget_variant_ok`` — blocks “muy”-only trims for TTS).
_MIN_MEANINGFUL_SAVINGS = 6

# Verbose → shorter (sorted by length descending inside _substitute_verbose_phrases).
_PHRASE_SUBSTITUTIONS: list[tuple[str, str]] = [
    ("estamos llevando a cabo", "hacemos"),
    ("están llevando a cabo", "hacen"),
    ("estan llevando a cabo", "hacen"),
    ("está llevando a cabo", "hace"),
    ("en comparación con", "frente a"),
    ("en relación con", "sobre"),
    ("con el fin de", "para"),
    ("a causa de", "por"),
    ("a través de", "por"),
    ("debido a que", "porque"),
    ("por lo tanto", "así"),
    ("sin embargo", "pero"),
    ("en este momento", "ahora"),
    ("en el caso de que", "si"),
    ("tener la capacidad de", "poder"),
    ("llevando a cabo", "haciendo"),
    ("llevar a cabo", "hacer"),
    ("dar inicio a", "iniciar"),
    ("tomar una decisión", "decidir"),
    ("minutos horas extra", "minutos extra"),
]

# Multi-word fillers removed first (longer phrases before shorter overlaps).
_FILLER_PHRASES: list[str] = [
    "la verdad es que",
    "en realidad",
    "básicamente",
    "o sea",
]

# Note: do not strip "este" — it breaks fixed phrases like "en este momento"
# before substitutions run (e.g. "En momento estamos...").
_FILLER_WORDS: list[str] = [
    "bueno",
    "pues",
    "eh",
]

_INTENSIFIERS: list[str] = [
    "muy",
    "realmente",
    "sumamente",
    "completamente",
]


def _clean_text(text: str) -> str:
    """Normalize whitespace; light punctuation cleanup (no word chopping)."""
    t = re.sub(r"\s+", " ", text).strip()
    # Collapse accidental space before common punctuation
    t = re.sub(r"\s+([.,;:!?¿¡])", r"\1", t)
    return t


def _substitute_verbose_phrases(text: str) -> str:
    """Replace long Spanish phrases with shorter equivalents."""
    t = text
    # Awkward MT phrase — (?i) keeps capitalization safe without extra branches.
    t = re.sub(r"(?i)\bminutos\s+horas\s+extra\b", "minutos extra", t)
    ordered = sorted(_PHRASE_SUBSTITUTIONS, key=lambda p: len(p[0]), reverse=True)
    # Two passes: first rewrite can expose shorter patterns (student-style).
    for _ in range(2):
        for old, new in ordered:
            t = re.sub(re.escape(old), new, t, flags=re.IGNORECASE)
    return t


def _combined_aggressive(baseline: str) -> str:
    """Subs (incl. llevar a cabo) + drop fillers + drop intensifiers."""
    t = _substitute_verbose_phrases(baseline)
    t = _remove_fillers(t)
    t = _remove_intensifiers(t)
    return _clean_text(t)


def _remove_fillers(text: str) -> str:
    """Drop common filler words and phrases (whole tokens only)."""
    t = text
    for phrase in sorted(_FILLER_PHRASES, key=len, reverse=True):
        t = re.sub(r"\b" + re.escape(phrase) + r"\b", " ", t, flags=re.IGNORECASE)
    for w in _FILLER_WORDS:
        t = re.sub(r"\b" + re.escape(w) + r"\b", " ", t, flags=re.IGNORECASE)
    return _clean_text(t)


def _remove_intensifiers(text: str) -> str:
    """Strip mild intensifiers where they appear as whole words."""
    t = text
    for w in _INTENSIFIERS:
        t = re.sub(r"\b" + re.escape(w) + r"\b", " ", t, flags=re.IGNORECASE)
    return _clean_text(t)


def _dedupe_preserve_order(strings: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for s in strings:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _phrase_table_only_shortening(baseline: str) -> str:
    """Text after phrase substitutions only (used to allow small fixes when in-budget)."""
    return _clean_text(_substitute_verbose_phrases(baseline))


def _in_budget_variant_ok(baseline: str, variant: str) -> bool:
    """Keep in-budget segment if clearly shorter, or if phrase rules alone produced it."""
    savings = len(baseline) - len(variant)
    if savings >= _MIN_MEANINGFUL_SAVINGS:
        return True
    solo = _phrase_table_only_shortening(baseline)
    return solo != baseline and variant == solo


def _plausible_spanish(s: str) -> bool:
    """Reject empty or clearly broken outputs (very loose check)."""
    if not s or not s.strip():
        return False
    if not any(ch.isalpha() for ch in s):
        return False
    # Broken leftover fragment ("En momento estamos...").
    if re.match(r"^\s*En\s+momento\b", s, flags=re.IGNORECASE):
        return False
    return True


def _estimated_speech_s(text: str) -> float:
    """Predicted spoken duration for *text* (aligned with ``alignment.SegmentMetrics``)."""
    return _estimate_duration(text)


def _fits_time_budget(text: str, budget_s: float) -> bool:
    return _estimated_speech_s(text) <= budget_s + 1e-9


def _longest_word_boundary_prefix_within_budget(
    text: str,
    *,
    baseline_len: int,
    budget_s: float,
    max_chars: int,
    min_frac: float = 0.6,
) -> str | None:
    """Drop trailing words until under caps; never mid-word.

    First tries both duration (:func:`_estimate_duration`) and ``max_chars``.
    If nothing satisfies duration (syllables can look “too long”), falls back to
    the longest prefix that still respects ``max_chars`` and *min_frac* — callers
    often apply the separate ~15 chars/s heuristic too.

    Keeps at least ~*min_frac* of the baseline character length (meaning preservation).
    """
    cleaned = _clean_text(text)
    if not cleaned:
        return None
    words = cleaned.split()
    min_keep = max(1, int(baseline_len * min_frac))
    for k in range(len(words), 0, -1):
        cand = " ".join(words[:k])
        if len(cand) < min_keep:
            continue
        if len(cand) > max_chars:
            continue
        if _fits_time_budget(cand, budget_s):
            return cand
    for k in range(len(words), 0, -1):
        cand = " ".join(words[:k])
        if min_keep <= len(cand) <= max_chars:
            return cand
    return None


def _collect_rule_variants(baseline: str) -> list[tuple[str, str]]:
    """Build distinct shortened strings with a short rationale tag."""
    results: list[tuple[str, str]] = []

    # Several paths: cumulative edits and single-rule passes so we get alternatives.
    sub = _clean_text(_substitute_verbose_phrases(baseline))
    sub_fill = _remove_fillers(sub)
    sub_fill_int = _remove_intensifiers(sub_fill)
    combo = _combined_aggressive(baseline)

    fill_only = _remove_fillers(baseline)
    int_only = _remove_intensifiers(baseline)
    fill_then_int = _remove_intensifiers(fill_only)

    labeled = [
        (sub, "sustitución de frases"),
        (sub_fill, "sustitución y sin muletillas"),
        (sub_fill_int, "sustitución, sin muletillas ni intensificadores"),
        (combo, "combinación completa"),
        (fill_only, "sin muletillas"),
        (int_only, "sin intensificadores"),
        (fill_then_int, "sin muletillas ni intensificadores"),
    ]

    for text, tag in labeled:
        ct = _clean_text(text)
        if _plausible_spanish(ct) and ct != baseline:
            results.append((ct, tag))

    return results


def get_shorter_translations(
    source_text: str,
    baseline_es: str,
    target_duration_s: float,
    context_prev: str = "",
    context_next: str = "",
) -> list[TranslationCandidate]:
    """Return shorter translation candidates that fit *target_duration_s*.

    .. admonition:: Student Assignment — Duration-Aware Translation Re-ranking

       Produces shorter target-language strings when the baseline is too long
       for the time budget (rule-based heuristics below).

       **Inputs**

       ============== ======== ==================================================
       Parameter      Type     Description
       ============== ======== ==================================================
       source_text    str      Original source-language segment text
       baseline_es    str      Baseline target-language translation (from argostranslate)
       target_duration_s float Time budget in seconds for this segment
       context_prev   str      Text of the preceding segment (for coherence)
       context_next   str      Text of the following segment (for coherence)
       ============== ======== ==================================================

       **Outputs**

       A list of ``TranslationCandidate`` objects, sorted shortest first.
       Each candidate has:

       - ``text``: the shortened target-language translation
       - ``char_count``: ``len(text)``
       - ``brevity_rationale``: short note on what was changed

       **Duration heuristic**: target-language TTS produces ~15 characters/second
       (or ~4.5 syllables/second for Romance languages).  So a 3-second budget
       ≈ 45 characters.

       **Approaches to consider** (pick one or combine):

       1. **Rule-based shortening** — strip filler words, use shorter synonyms
          from a lookup table, contract common phrases
          (e.g. "en este momento" → "ahora").
       2. **Multiple translation backends** — call argostranslate with
          paraphrased input, or use a second translation model, then pick
          the shortest output that preserves meaning.
       3. **LLM re-ranking** — use an LLM (e.g. via an API) to generate
          condensed alternatives.  This was the previous approach but adds
          latency, cost, and a runtime dependency.
       4. **Hybrid** — rule-based first, fall back to LLM only for segments
          that still exceed the budget.

       **Evaluation criteria**: callers often pick near ``target_duration_s`` using
       chars/sec or duration estimates; candidates here are ordered so time-fitting,
       shorter estimates come first.

    Returns:
        ``TranslationCandidate`` rows sorted by fit to the time budget (see
        :func:`foreign_whispers.alignment._estimate_duration`), then predicted duration,
        then length.  When the baseline already fits the budget, returns ``[]`` unless
        a rewrite clears :func:`_in_budget_variant_ok`.
    """
    del source_text, context_prev, context_next  # reserved for coherence-aware extensions

    baseline_clean = _clean_text(baseline_es)
    if not baseline_clean:
        return []

    max_chars = int(target_duration_s * _CHARS_PER_SECOND)
    # Already within the coarse char ceiling or spoken-time budget — do not shorten.
    if len(baseline_clean) <= max_chars:
        return []
    if _fits_time_budget(baseline_clean, target_duration_s):
        return []

    trim_budget_chars = max(1, max_chars)

    raw_variants = _collect_rule_variants(baseline_clean)
    deduped: list[tuple[str, str]] = []
    seen_text: set[str] = set()
    for text, tag in raw_variants:
        if text in seen_text:
            continue
        seen_text.add(text)
        deduped.append((text, tag))

    # Plausible + strictly shorter than baseline (same length rewrite is not a candidate).
    shorter_pairs: list[tuple[str, str]] = [
        (t, r)
        for t, r in deduped
        if _plausible_spanish(t) and len(t) < len(baseline_clean)
    ]

    baseline_fits_budget = _fits_time_budget(baseline_clean, target_duration_s)

    # Last-resort: trim trailing words after rule passes (baseline still hot).
    if not baseline_fits_budget:
        combo_aggressive = _combined_aggressive(baseline_clean)
        for src in _dedupe_preserve_order([combo_aggressive, baseline_clean]):
            trimmed = _longest_word_boundary_prefix_within_budget(
                src,
                baseline_len=len(baseline_clean),
                budget_s=target_duration_s,
                max_chars=trim_budget_chars,
            )
            if (
                trimmed
                and trimmed != baseline_clean
                and len(trimmed) < len(baseline_clean)
                and _plausible_spanish(trimmed)
            ):
                shorter_pairs.append((trimmed, "recorte por palabras"))

    dedup_final: list[tuple[str, str]] = []
    seen_final: set[str] = set()
    for t, r in shorter_pairs:
        if t not in seen_final:
            seen_final.add(t)
            dedup_final.append((t, r))
    shorter_pairs = dedup_final

    if not shorter_pairs:
        return []

    if baseline_fits_budget:
        shorter_pairs = [
            (t, r)
            for t, r in shorter_pairs
            if _in_budget_variant_ok(baseline_clean, t)
        ]
        if not shorter_pairs:
            return []

    # Prefer candidates inside both duration + loose char ceilings when possible.
    if not baseline_fits_budget:
        under = [
            (t, r)
            for t, r in shorter_pairs
            if _fits_time_budget(t, target_duration_s) and len(t) <= max_chars
        ]
        ordered_pairs = under if under else shorter_pairs
    else:
        ordered_pairs = shorter_pairs

    ordered_pairs.sort(
        key=lambda item: (
            0
            if _fits_time_budget(item[0], target_duration_s)
            and len(item[0]) <= max_chars
            else 1,
            _estimated_speech_s(item[0]),
            len(item[0]),
            item[0],
        )
    )

    logger.debug(
        "get_shorter_translations: budget %.1fs → max_chars=%d, baseline_est=%.3fs, n=%d",
        target_duration_s,
        max_chars,
        _estimated_speech_s(baseline_clean),
        len(ordered_pairs),
    )

    return [
        TranslationCandidate(
            text=t,
            char_count=len(t),
            brevity_rationale=f"Acortamiento reglas ({reason})",
        )
        for t, reason in ordered_pairs
    ]
