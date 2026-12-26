"""Advisory pitch, resonance, energy, and prosody analysis.

HARD POLICY:
- NEVER shift, flatten, or normalize clip pitch to a single register.
- Preserve natural lows, highs, voice shifts, emphasis, and Vietnamese lexical tones.
- Every inferred prosody/style/emotion tag is a SUGGESTION requiring human review
  (``tags_require_review: True``), never ground truth or automatic approval.
"""

from __future__ import annotations

import collections
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Canonical Section 9 prosody / category tag vocabulary (advisory suggestions only)
PROSODY_TAG_VOCABULARY: Tuple[str, ...] = (
    "normal",
    "low",
    "high",
    "rise",
    "fall",
    "fast",
    "slow",
    "question",
    "exclamation",
    "dialogue",
    "narration",
    "emphasis",
    "english",
    "foreign_name",
    "pitch_uncertain",
    "speaker_uncertain",
)

# Explicit taxonomy separating distinct acoustic/linguistic phenomena that must
# NOT be conflated during data review, training, or inference evaluation.
PROSODY_FACTOR_TAXONOMY: Dict[str, str] = {
    "natural_speaker_pitch": (
        "Baseline narrator F0 register relative to the same recording source's median; "
        "natural low/high variation must be preserved and never flattened."
    ),
    "emphasis_variation": (
        "Localized pitch excursion co-occurring with energy/loudness contrast for "
        "narrative or contrastive stress."
    ),
    "vietnamese_sentence_intonation": (
        "Utterance-level F0 trend and phrase-final slope (rising/falling contour, "
        "questions, exclamations, dialogue vs narration)."
    ),
    "lexical_tone": (
        "Syllable-scale Vietnamese 6-tone F0 movement (huyền, sắc, hỏi, ngã, nặng, ngang); "
        "rapid short-window F0 contours are linguistic tone, not speaker change or drift."
    ),
    "mic_spectral_level_differences": (
        "Recording-source baseline level/spectral/room differences across different mics "
        "or sessions; evaluate per source rather than normalizing across recordings."
    ),
    "volume_changes": (
        "Intra-utterance RMS loudness shifts (whispering, leaning in/out, raised voice) "
        "measured from energy contour independently of F0."
    ),
    "f0_measurement_uncertainty": (
        "Pitch tracker error risk from short duration, low voiced fraction, background "
        "noise/music, creaky voice, or octave halving/doubling jumps (>= 7 semitones)."
    ),
    "model_pitch_drift": (
        "Cross-chunk median F0 shift during TTS inference (advisory signal for listening, "
        "distinct from natural source-recording prosody and not speaker identity proof)."
    ),
}

_DIALOGUE_RE = re.compile(r'["“”「」『』«»]|^\s*[-–—]\s+|\s+[-–—]\s+|:[\s]*["“”A-ZÀ-Ỹ]')
_INTERJECTION_RE = re.compile(
    r"(?<!\w)(?:ủa|ôi|ối|trời ơi|chết tiệt|khoan đã|hả|á|ơ|ồ|ê)(?!\w)",
    re.IGNORECASE,
)
_BOOSTABLE_TRAIN_TAGS = frozenset(
    {
        "low",
        "high",
        "rise",
        "fall",
        "fast",
        "slow",
        "question",
        "exclamation",
        "dialogue",
        "emphasis",
        "english",
        "foreign_name",
    }
)
_UNCERTAIN_TAGS = frozenset({"pitch_uncertain", "speaker_uncertain", "contour_uncertain"})


def _resample_to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return x
    try:
        import soxr

        return np.asarray(soxr.resample(x, sr, 16000), dtype=np.float32)
    except Exception:
        pass
    try:
        from scipy.signal import resample_poly

        g = math.gcd(int(sr), 16000)
        return np.asarray(resample_poly(x, 16000 // g, int(sr) // g), dtype=np.float32)
    except Exception:
        n_out = max(1, int(round(len(x) * 16000.0 / sr)))
        xp = np.linspace(0.0, 1.0, len(x), endpoint=False)
        xq = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(xq, xp, x).astype(np.float32)


def _numpy_yin_f0(
    x: np.ndarray,
    sr: int = 16000,
    fmin: float = 50.0,
    fmax: float = 500.0,
    frame_length: int = 1024,
    hop_length: int = 320,
    threshold: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic pure-NumPy YIN F0 fallback when librosa is unavailable."""
    n = len(x)
    if n < frame_length:
        x = np.pad(x, (0, frame_length - n))
    n_frames = 1 + (len(x) - frame_length) // hop_length
    tau_min = max(2, int(sr / fmax))
    tau_max = min(frame_length // 2, int(sr / fmin))

    f0 = np.full(n_frames, np.nan, dtype=np.float64)
    voiced = np.zeros(n_frames, dtype=bool)
    prob = np.zeros(n_frames, dtype=np.float64)

    fft_size = 1 << (frame_length * 2 - 1).bit_length()
    for idx in range(n_frames):
        frame = x[idx * hop_length : idx * hop_length + frame_length].astype(np.float64)
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms < 0.002:
            continue
        frame = frame - np.mean(frame)
        # Difference function via autocorrelation
        spec = np.fft.rfft(frame, n=fft_size)
        acf = np.fft.irfft(spec * np.conj(spec), n=fft_size)[: tau_max + 1]
        sq = frame * frame
        cs = np.concatenate(([0.0], np.cumsum(sq)))
        # Energy terms for tau = 0..tau_max on first half window W = frame_length - tau_max
        w_len = frame_length - tau_max
        e0 = cs[w_len]
        taus = np.arange(0, tau_max + 1)
        e_tau = cs[w_len + taus] - cs[taus]
        # Exact cross-correlation over window w_len via FFT
        f_a = np.fft.rfft(frame[:w_len], n=fft_size)
        f_b = np.fft.rfft(frame, n=fft_size)
        cross = np.fft.irfft(np.conj(f_a) * f_b, n=fft_size)[: tau_max + 1]
        d = np.maximum(0.0, e0 + e_tau - 2.0 * cross)
        d[0] = 0.0
        cmndf = np.ones_like(d)
        running = np.cumsum(d[1:])
        denom = np.where(running > 1e-12, running, 1e-12)
        cmndf[1:] = d[1:] * np.arange(1, tau_max + 1) / denom

        search = cmndf[tau_min : tau_max + 1]
        below = np.flatnonzero(search < threshold)
        if below.size:
            best_rel = int(below[0])
            while best_rel + 1 < len(search) and search[best_rel + 1] < search[best_rel]:
                best_rel += 1
        else:
            best_rel = int(np.argmin(search))
        tau = tau_min + best_rel
        min_val = float(cmndf[tau])
        confidence = float(np.clip(1.0 - min_val, 0.0, 1.0))
        prob[idx] = confidence
        if min_val < 0.35:
            # Parabolic interpolation around tau
            if tau_min < tau < tau_max:
                y0, y1, y2 = cmndf[tau - 1], cmndf[tau], cmndf[tau + 1]
                denom_p = 2.0 * (2.0 * y1 - y2 - y0)
                shift = (y2 - y0) / denom_p if abs(denom_p) > 1e-12 else 0.0
                tau_refined = tau + float(np.clip(shift, -0.5, 0.5))
            else:
                tau_refined = float(tau)
            hz = sr / max(tau_refined, 1e-6)
            if fmin <= hz <= fmax:
                f0[idx] = hz
                voiced[idx] = confidence >= 0.5

    return f0, voiced, prob


def _extract_f0(x16k: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    try:
        import librosa

        f0, voiced, probability = librosa.pyin(
            x16k,
            sr=16000,
            fmin=50,
            fmax=500,
            frame_length=1024,
            hop_length=320,
            resolution=0.2,
            n_thresholds=50,
        )
        return (
            np.asarray(f0, dtype=np.float64),
            np.asarray(voiced, dtype=bool),
            np.asarray(probability, dtype=np.float64),
            "librosa_pyin",
        )
    except Exception:
        f0, voiced, probability = _numpy_yin_f0(x16k, sr=16000)
        return f0, voiced, probability, "numpy_yin_fallback"


def contour(f0, keep):
    """Compare consecutive voiced windows (~240 ms each), without bridging long pauses."""
    windows = []
    for i in range(0, len(f0), 12):
        values = f0[i : i + 12][keep[i : i + 12]]
        if len(values) >= 5:
            windows.append((i, float(np.median(values))))
    steps = [
        float(12 * np.log2(b / a))
        for (i, a), (j, b) in zip(windows, windows[1:])
        if j - i == 12 and a > 0 and b > 0
    ]
    return dict(
        adjacent_windows=len(steps),
        window_hz=windows,
        rise_st=max([0.0] + steps),
        fall_st=min([0.0] + steps),
    )


def _compute_energy_and_pauses(
    x: np.ndarray,
    sr: int,
    hop_s: float = 0.02,
    min_pause_s: float = 0.08,
) -> Dict[str, Any]:
    """Compute energy contour, sudden volume jump, pause durations, and burst speaking rate."""
    duration_s = float(len(x) / sr) if sr > 0 else 0.0
    hop = max(1, int(round(sr * hop_s)))
    n_frames = len(x) // hop
    if n_frames == 0:
        return {
            "duration_s": duration_s,
            "energy_contour": {"times_s": [], "rms_db": [], "hop_s": hop_s},
            "energy_median_db": None,
            "energy_p10_db": None,
            "energy_p90_db": None,
            "energy_range_db": 0.0,
            "energy_peak_db": None,
            "energy_jump_db": 0.0,
            "sudden_volume_change": False,
            "pause_durations_s": [],
            "pause_count": 0,
            "total_pause_s": duration_s,
            "max_pause_s": duration_s,
            "mean_pause_s": duration_s if duration_s > 0 else 0.0,
            "lead_silence_s": duration_s,
            "tail_silence_s": 0.0,
            "active_speech_s": 0.0,
            "pause_fraction": 1.0 if duration_s > 0 else 0.0,
            "speaking_rate_bursts_per_s": 0.0,
            "speech_burst_count": 0,
        }

    frames = x[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    times_s = (np.arange(n_frames) * hop_s).astype(np.float64)

    peak_db = float(np.max(rms_db))
    p90_all = float(np.percentile(rms_db, 90))
    # Activity threshold relative to speech level, floored at -50 dB
    active_thresh_db = max(-50.0, p90_all - 25.0)
    active_mask = rms_db > active_thresh_db

    if np.any(active_mask):
        active_idx = np.flatnonzero(active_mask)
        first_active = int(active_idx[0])
        last_active = int(active_idx[-1])
        lead_silence_s = float(first_active * hop_s)
        tail_silence_s = float((n_frames - last_active - 1) * hop_s)

        # Internal pauses between first_active and last_active
        pause_durations: List[float] = []
        min_pause_frames = max(1, int(round(min_pause_s / hop_s)))
        run = 0
        for flag in active_mask[first_active : last_active + 1]:
            if not flag:
                run += 1
            else:
                if run >= min_pause_frames:
                    pause_durations.append(round(float(run * hop_s), 4))
                run = 0
        active_speech_s = float(np.count_nonzero(active_mask) * hop_s)
        active_db = rms_db[active_mask]
        e_med = float(np.median(active_db))
        e_p10 = float(np.percentile(active_db, 10))
        e_p90 = float(np.percentile(active_db, 90))
        e_range = float(e_p90 - e_p10)

        # Measure sudden volume change over 100ms active blocks (5 frames @ 20ms)
        block = 5
        block_db: List[Tuple[int, float]] = []
        for i in range(0, n_frames - block + 1, block):
            if np.mean(active_mask[i : i + block]) >= 0.6:
                block_db.append((i, float(np.median(rms_db[i : i + block]))))
        jumps = [
            abs(b - a)
            for (i1, a), (i2, b) in zip(block_db, block_db[1:])
            if i2 - i1 <= block * 2
        ]
        energy_jump_db = float(max(jumps)) if jumps else 0.0
    else:
        lead_silence_s = duration_s
        tail_silence_s = 0.0
        pause_durations = []
        active_speech_s = 0.0
        e_med = float(np.median(rms_db))
        e_p10 = float(np.percentile(rms_db, 10))
        e_p90 = float(np.percentile(rms_db, 90))
        e_range = 0.0
        energy_jump_db = 0.0

    # Estimate speech burst count (approximate syllable nuclei) from 10ms envelope
    burst_count = 0
    if active_speech_s > 0.05:
        hop10 = max(1, int(round(sr * 0.01)))
        n10 = len(x) // hop10
        if n10 > 0:
            env10 = np.sqrt(np.mean(x[: n10 * hop10].reshape(n10, hop10) ** 2, axis=1) + 1e-12)
            peak10 = float(np.max(env10))
            if peak10 > 1e-5:
                on = env10 > peak10 * (10.0 ** (-18.0 / 20.0))
                start = last_on = None
                bursts = []
                for idx, o in enumerate(on):
                    if o:
                        if start is None:
                            start = idx
                        elif idx - last_on > 6:
                            bursts.append((start, last_on))
                            start = idx
                        last_on = idx
                if start is not None:
                    bursts.append((start, last_on))
                burst_count = sum(1 for a, b in bursts if (b - a + 1) >= 3)

    total_pause_s = float(sum(pause_durations))
    max_pause_s = float(max(pause_durations)) if pause_durations else 0.0
    mean_pause_s = float(np.mean(pause_durations)) if pause_durations else 0.0
    pause_fraction = float(
        np.clip((lead_silence_s + tail_silence_s + total_pause_s) / max(duration_s, 1e-6), 0.0, 1.0)
    )

    # Compact downsampled contour for plotting/JSON (<= 250 points)
    step = max(1, n_frames // 250)
    energy_contour = {
        "times_s": [round(float(t), 3) for t in times_s[::step]],
        "rms_db": [round(float(v), 2) for v in rms_db[::step]],
        "hop_s": round(float(hop_s * step), 4),
    }

    return {
        "duration_s": round(duration_s, 4),
        "energy_contour": energy_contour,
        "energy_median_db": round(e_med, 2),
        "energy_p10_db": round(e_p10, 2),
        "energy_p90_db": round(e_p90, 2),
        "energy_range_db": round(e_range, 2),
        "energy_peak_db": round(peak_db, 2),
        "energy_jump_db": round(energy_jump_db, 2),
        "sudden_volume_change": bool(energy_jump_db >= 10.0 or e_range >= 15.0),
        "pause_durations_s": pause_durations,
        "pause_count": len(pause_durations),
        "total_pause_s": round(total_pause_s, 4),
        "max_pause_s": round(max_pause_s, 4),
        "mean_pause_s": round(mean_pause_s, 4),
        "lead_silence_s": round(lead_silence_s, 4),
        "tail_silence_s": round(tail_silence_s, 4),
        "active_speech_s": round(active_speech_s, 4),
        "pause_fraction": round(pause_fraction, 4),
        "speaking_rate_bursts_per_s": round(float(burst_count / active_speech_s), 3)
        if active_speech_s >= 0.2
        else None,
        "speech_burst_count": int(burst_count),
    }


def _linear_slope_st_per_s(
    times_s: np.ndarray,
    f0_hz: np.ndarray,
    ref_hz: float,
) -> Optional[float]:
    if len(times_s) < 4 or ref_hz <= 0:
        return None
    t_span = float(times_s[-1] - times_s[0])
    if t_span < 0.08:
        return None
    st = 12.0 * np.log2(np.maximum(f0_hz, 1e-6) / ref_hz)
    t_mean = float(np.mean(times_s))
    st_mean = float(np.mean(st))
    denom = float(np.sum((times_s - t_mean) ** 2))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum((times_s - t_mean) * (st - st_mean)) / denom)


def _build_factor_analysis(
    metrics: Mapping[str, Any],
    *,
    text: Optional[str] = None,
    reference_hz: Optional[float] = None,
    speaker_similarity: Optional[float] = None,
    speaker_threshold: Optional[float] = None,
    drift_semitones: Optional[float] = None,
) -> Dict[str, Any]:
    """Explicitly separate natural pitch, emphasis, sentence intonation, lexical tone,
    mic/level differences, volume changes, F0 measurement uncertainty, and model pitch drift.
    """
    median_hz = metrics.get("median_hz")
    offset_st = None
    if median_hz and reference_hz and reference_hz > 0:
        offset_st = float(12.0 * np.log2(median_hz / reference_hz))
    rise_st = float(metrics.get("rise_st") or 0.0)
    fall_st = float(metrics.get("fall_st") or 0.0)
    max_jump = float(metrics.get("max_pitch_jump_st") or max(abs(rise_st), abs(fall_st)))
    pitch_range_st = float(metrics.get("pitch_range_st") or 0.0)
    slope = metrics.get("pitch_slope_st_per_s")
    final_slope = metrics.get("final_slope_st_per_s")
    energy_range_db = float(metrics.get("energy_range_db") or 0.0)
    energy_jump_db = float(metrics.get("energy_jump_db") or 0.0)
    uncertainty = float(metrics.get("f0_uncertainty_score") if metrics.get("f0_uncertainty_score") is not None else 1.0)
    voiced_frac = float(metrics.get("voiced_fraction") or 0.0)
    octave_risk = bool(max_jump >= 7.0 or (offset_st is not None and abs(offset_st) >= 7.0))

    return {
        "natural_speaker_pitch": {
            "median_hz": median_hz,
            "source_reference_hz": reference_hz,
            "offset_from_source_st": round(offset_st, 3) if offset_st is not None else None,
            "register_suggestion": (
                "uncertain"
                if median_hz is None
                else "low"
                if (offset_st is not None and offset_st < -2.0)
                else "high"
                if (offset_st is not None and offset_st > 2.0)
                else "normal"
            ),
            "note": PROSODY_FACTOR_TAXONOMY["natural_speaker_pitch"],
        },
        "emphasis_variation": {
            "pitch_range_st": round(pitch_range_st, 3),
            "max_pitch_jump_st": round(max_jump, 3),
            "energy_range_db": round(energy_range_db, 2),
            "detected_suggestion": bool(
                (pitch_range_st >= 5.0 or max_jump >= 4.0)
                and (energy_range_db >= 8.0 or energy_jump_db >= 6.0)
            ),
            "note": PROSODY_FACTOR_TAXONOMY["emphasis_variation"],
        },
        "vietnamese_sentence_intonation": {
            "pitch_slope_st_per_s": round(float(slope), 3) if slope is not None else None,
            "final_slope_st_per_s": round(float(final_slope), 3) if final_slope is not None else None,
            "has_question_mark": bool(text and "?" in text),
            "has_exclamation_mark": bool(text and "!" in text),
            "note": PROSODY_FACTOR_TAXONOMY["vietnamese_sentence_intonation"],
        },
        "lexical_tone": {
            "short_window_movement_present": bool(pitch_range_st >= 1.5 and voiced_frac >= 0.15),
            "must_not_treat_as_drift_or_speaker_change": True,
            "note": PROSODY_FACTOR_TAXONOMY["lexical_tone"],
        },
        "mic_spectral_level_differences": {
            "energy_median_db": metrics.get("energy_median_db"),
            "evaluate_per_source_only": True,
            "cross_source_normalization_applied": False,
            "note": PROSODY_FACTOR_TAXONOMY["mic_spectral_level_differences"],
        },
        "volume_changes": {
            "energy_range_db": round(energy_range_db, 2),
            "energy_jump_db": round(energy_jump_db, 2),
            "sudden_volume_change": bool(metrics.get("sudden_volume_change", False)),
            "independent_of_f0_shift": bool(
                metrics.get("sudden_volume_change", False) and max_jump < 2.0
            ),
            "note": PROSODY_FACTOR_TAXONOMY["volume_changes"],
        },
        "f0_measurement_uncertainty": {
            "uncertainty_score": round(uncertainty, 3),
            "voiced_fraction": round(voiced_frac, 4),
            "octave_error_risk": octave_risk,
            "f0_backend": metrics.get("f0_backend"),
            "pitch_uncertain": bool(median_hz is None or voiced_frac < 0.15 or uncertainty >= 0.55),
            "note": PROSODY_FACTOR_TAXONOMY["f0_measurement_uncertainty"],
        },
        "model_pitch_drift": {
            "document_shift_st": round(float(drift_semitones), 3) if drift_semitones is not None else None,
            "applicable_only_to_tts_inference": True,
            "speaker_similarity": speaker_similarity,
            "speaker_threshold": speaker_threshold,
            "note": PROSODY_FACTOR_TAXONOMY["model_pitch_drift"],
        },
    }


def classify_prosody_tags(
    metrics: Mapping[str, Any],
    *,
    text: Optional[str] = None,
    reference_hz: Optional[float] = None,
    speaker_similarity: Optional[float] = None,
    speaker_threshold: Optional[float] = None,
    source_stats: Optional[Mapping[str, Any]] = None,
    existing_flags: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Generate advisory prosody/category tag SUGGESTIONS requiring human review.

    Returns canonical ``suggested_tags`` from ``PROSODY_TAG_VOCABULARY``, explicit
    ``tags_require_review: True``, ``tag_status: "suggested_requires_human_review"``,
    ``tag_evidence``, and ``legacy_prosody_tags`` for backwards compatibility.
    """
    tags: List[str] = []
    legacy: List[str] = []
    evidence: Dict[str, Any] = {}
    flags_set = set(existing_flags or ())

    def _add(tag: str, why: Any) -> None:
        if tag in PROSODY_TAG_VOCABULARY and tag not in tags:
            tags.append(tag)
            evidence[tag] = why

    median_hz = metrics.get("median_hz")
    voiced_fraction = float(metrics.get("voiced_fraction") or 0.0)
    uncertainty = float(
        metrics.get("f0_uncertainty_score")
        if metrics.get("f0_uncertainty_score") is not None
        else (1.0 if median_hz is None else 0.0)
    )
    rise_st = float(metrics.get("rise_st") or 0.0)
    fall_st = float(metrics.get("fall_st") or 0.0)
    pitch_range_st = float(metrics.get("pitch_range_st") or 0.0)
    max_jump_st = float(metrics.get("max_pitch_jump_st") or max(abs(rise_st), abs(fall_st)))
    slope = metrics.get("pitch_slope_st_per_s")
    final_slope = metrics.get("final_slope_st_per_s")
    adj_win = metrics.get("adjacent_windows")
    energy_range_db = float(metrics.get("energy_range_db") or 0.0)
    energy_jump_db = float(metrics.get("energy_jump_db") or 0.0)

    # 1. Pitch uncertainty vs reliable register/contour
    pitch_uncertain = (
        median_hz is None
        or (metrics.get("voiced_fraction") is not None and voiced_fraction < 0.15)
        or uncertainty >= 0.55
    )
    offset_st: Optional[float] = None
    if median_hz is not None and reference_hz and reference_hz > 0:
        offset_st = float(12.0 * np.log2(median_hz / reference_hz))

    if pitch_uncertain:
        _add(
            "pitch_uncertain",
            {
                "median_hz": median_hz,
                "voiced_fraction": round(voiced_fraction, 4),
                "f0_uncertainty_score": round(uncertainty, 3),
            },
        )
        legacy.append("pitch_uncertain")
    else:
        if adj_win is not None and int(adj_win) == 0:
            legacy.append("contour_uncertain")
        if offset_st is not None:
            if offset_st < -2.0:
                _add("low", {"offset_st": round(offset_st, 3), "reference_hz": reference_hz})
                legacy.append("low")
            elif offset_st > 2.0:
                _add("high", {"offset_st": round(offset_st, 3), "reference_hz": reference_hz})
                legacy.append("high")
            else:
                legacy.append("middle")
        else:
            legacy.append("middle")

        if rise_st >= 3.0 or (
            slope is not None and float(slope) >= 2.5 and pitch_range_st >= 2.0
        ) or (
            final_slope is not None and float(final_slope) >= 3.0 and pitch_range_st >= 1.5
        ):
            _add(
                "rise",
                {
                    "rise_st": round(rise_st, 3),
                    "pitch_slope_st_per_s": round(float(slope), 3) if slope is not None else None,
                    "final_slope_st_per_s": round(float(final_slope), 3) if final_slope is not None else None,
                },
            )
            legacy.append("rise")

        if fall_st <= -3.0 or (
            slope is not None and float(slope) <= -2.5 and pitch_range_st >= 2.0
        ) or (
            final_slope is not None and float(final_slope) <= -3.0 and pitch_range_st >= 1.5
        ):
            _add(
                "fall",
                {
                    "fall_st": round(fall_st, 3),
                    "pitch_slope_st_per_s": round(float(slope), 3) if slope is not None else None,
                    "final_slope_st_per_s": round(float(final_slope), 3) if final_slope is not None else None,
                },
            )
            legacy.append("fall")

        jump_metric = max(abs(offset_st or 0.0), rise_st, -fall_st)
        if jump_metric >= 7.0:
            legacy.append("listen_pitch_jump")

    # 2. Speaker uncertainty
    spk_uncertain = False
    spk_why: Dict[str, Any] = {}
    if speaker_similarity is not None and speaker_threshold is not None and speaker_similarity < speaker_threshold:
        spk_uncertain = True
        spk_why = {"speaker_similarity": speaker_similarity, "threshold": speaker_threshold}
    elif flags_set & {"speaker_outlier_investigate", "speaker_uncertain", "speaker_embedding_missing"}:
        spk_uncertain = True
        spk_why = {"flags": sorted(flags_set & {"speaker_outlier_investigate", "speaker_uncertain", "speaker_embedding_missing"})}
    if spk_uncertain:
        _add("speaker_uncertain", spk_why)

    # 3. Speaking rate (fast / slow)
    wps = metrics.get("speaking_rate_wps")
    bps = metrics.get("speaking_rate_bursts_per_s")
    fast_wps = float((source_stats or {}).get("fast_wps_threshold", 4.6))
    slow_wps = float((source_stats or {}).get("slow_wps_threshold", 2.1))
    if wps is not None:
        if float(wps) >= fast_wps:
            _add("fast", {"speaking_rate_wps": round(float(wps), 3), "threshold": fast_wps})
        elif 0.0 < float(wps) <= slow_wps:
            _add("slow", {"speaking_rate_wps": round(float(wps), 3), "threshold": slow_wps})
    elif bps is not None:
        if float(bps) >= 5.5:
            _add("fast", {"speaking_rate_bursts_per_s": round(float(bps), 3)})
        elif 0.0 < float(bps) <= 2.0:
            _add("slow", {"speaking_rate_bursts_per_s": round(float(bps), 3)})

    # 4. Text-derived linguistic & discourse suggestions
    if text and text.strip():
        txt = text.strip()
        if "?" in txt:
            _add("question", {"punctuation": "?"})
        if "!" in txt or _INTERJECTION_RE.search(txt):
            _add("exclamation", {"punctuation_or_interjection": True})
        if _DIALOGUE_RE.search(txt):
            _add("dialogue", {"dialogue_marker": True})
        else:
            _add("narration", {"dialogue_marker": False})

        try:
            from text_pipeline import detect_english_and_foreign_terms

            detected = detect_english_and_foreign_terms(txt)
            if detected["has_english"]:
                _add("english", {"terms": detected["english"]})
            if detected["has_foreign_name"]:
                _add("foreign_name", {"terms": detected["foreign_names"]})
        except Exception:
            pass

    # 5. Emphasis (requires pitch excursion + energy or exclamation evidence, NOT volume alone)
    if not pitch_uncertain:
        strong_pitch = pitch_range_st >= 5.0 or max_jump_st >= 4.0
        energy_support = energy_range_db >= 8.0 or energy_jump_db >= 6.0
        if (strong_pitch and energy_support) or (strong_pitch and "exclamation" in tags):
            _add(
                "emphasis",
                {
                    "pitch_range_st": round(pitch_range_st, 3),
                    "max_pitch_jump_st": round(max_jump_st, 3),
                    "energy_range_db": round(energy_range_db, 2),
                    "energy_jump_db": round(energy_jump_db, 2),
                },
            )

    # 6. Normal baseline register/delivery tag
    if (
        not pitch_uncertain
        and not spk_uncertain
        and "low" not in tags
        and "high" not in tags
        and "fast" not in tags
        and "slow" not in tags
    ):
        _add("normal", {"within_baseline_register_and_rate": True})

    return {
        "suggested_tags": tags,
        "prosody_tags": list(tags),
        "tags_require_review": True,
        "tag_status": "suggested_requires_human_review",
        "tag_evidence": evidence,
        "legacy_prosody_tags": legacy,
    }


def pitch_summary(wav, sr, *, text: Optional[str] = None) -> Dict[str, Any]:
    """Compute advisory pitch, contour, timing, pause, and energy summary.

    Never modifies the audio waveform or flattens pitch. Preserves all legacy
    keys while exposing full Section 9 prosody metrics and review-required tags.
    """
    x = np.asarray(wav, np.float32).reshape(-1)
    energy_pause = _compute_energy_and_pauses(x, int(sr))
    words = len(re.findall(r"\w+", text)) if text and text.strip() else 0
    speaking_rate_wps = (
        round(float(words / energy_pause["active_speech_s"]), 3)
        if words > 0 and energy_pause["active_speech_s"] >= 0.15
        else None
    )

    empty: Dict[str, Any] = {
        "median_hz": None,
        "p10_hz": None,
        "p90_hz": None,
        "f0_min_hz": None,
        "f0_max_hz": None,
        "pitch_range_hz": None,
        "pitch_range_st": None,
        "voiced_fraction": 0.0,
        "adjacent_windows": 0,
        "window_hz": [],
        "rise_st": 0.0,
        "fall_st": 0.0,
        "max_pitch_jump_st": 0.0,
        "pitch_slope_st_per_s": None,
        "final_slope_st_per_s": None,
        "pitch_contour": {
            "times_s": [],
            "f0_hz": [],
            "voiced": [],
            "window_hz": [],
            "adjacent_windows": 0,
            "rise_st": 0.0,
            "fall_st": 0.0,
            "hop_s": 0.02,
        },
        "speaking_rate_wps": speaking_rate_wps,
        **energy_pause,
        "mean_voiced_probability": 0.0,
        "f0_uncertainty_score": 1.0,
        "octave_error_risk": False,
        "f0_backend": None,
        "estimated_only": True,
        "audio_pitch_modified": False,
        "pitch_normalization_applied": False,
    }

    if len(x) / sr < 0.15 or not np.isfinite(x).all() or float(np.sqrt(np.mean(x * x))) < 0.002:
        empty["factor_analysis"] = _build_factor_analysis(empty, text=text)
        tag_info = classify_prosody_tags(empty, text=text)
        empty.update(
            suggested_tags=tag_info["suggested_tags"],
            prosody_tags=tag_info["prosody_tags"],
            tags_require_review=True,
            tag_status=tag_info["tag_status"],
            tag_evidence=tag_info["tag_evidence"],
        )
        return empty

    x16 = _resample_to_16k(x, int(sr))
    f0, voiced, probability, backend = _extract_f0(x16)
    empty["f0_backend"] = backend

    keep = voiced & np.isfinite(f0) & (probability >= 0.5)
    if np.count_nonzero(keep) < 8:
        empty["voiced_fraction"] = float(np.mean(keep)) if len(keep) else 0.0
        empty["factor_analysis"] = _build_factor_analysis(empty, text=text)
        tag_info = classify_prosody_tags(empty, text=text)
        empty.update(
            suggested_tags=tag_info["suggested_tags"],
            prosody_tags=tag_info["prosody_tags"],
            tags_require_review=True,
            tag_status=tag_info["tag_status"],
            tag_evidence=tag_info["tag_evidence"],
        )
        return empty

    values = f0[keep]
    median_hz = float(np.median(values))
    p10_hz = float(np.quantile(values, 0.10))
    p90_hz = float(np.quantile(values, 0.90))
    f0_min_hz = float(np.min(values))
    f0_max_hz = float(np.max(values))
    pitch_range_hz = float(p90_hz - p10_hz)
    pitch_range_st = float(12.0 * np.log2(max(p90_hz, 1e-6) / max(p10_hz, 1e-6)))
    voiced_fraction = float(np.mean(keep))

    c_info = contour(f0, voiced & np.isfinite(f0) & (probability >= 0.1))
    max_pitch_jump_st = float(max(abs(c_info["rise_st"]), abs(c_info["fall_st"])))

    hop_s = 320.0 / 16000.0
    frame_times = np.arange(len(f0), dtype=np.float64) * hop_s
    voiced_times = frame_times[keep]
    pitch_slope = _linear_slope_st_per_s(voiced_times, values, median_hz)

    tail_count = max(4, int(math.ceil(len(values) * 0.35)))
    final_slope = _linear_slope_st_per_s(voiced_times[-tail_count:], values[-tail_count:], median_hz)

    mean_prob = float(np.mean(probability[keep]))
    # Uncertainty combines low voicing, low pYIN posterior, and octave-jump anomalies
    unc = 0.0
    if voiced_fraction < 0.25:
        unc += (0.25 - voiced_fraction) * 2.0
    if mean_prob < 0.75:
        unc += (0.75 - mean_prob) * 1.2
    if c_info["adjacent_windows"] == 0:
        unc += 0.25
    if max_pitch_jump_st >= 10.0:
        unc += 0.25
    f0_uncertainty_score = float(np.clip(unc, 0.0, 1.0))

    step = max(1, len(f0) // 250)
    pitch_contour = {
        "times_s": [round(float(t), 3) for t in frame_times[::step]],
        "f0_hz": [round(float(v), 2) if (k and np.isfinite(v)) else None for v, k in zip(f0[::step], keep[::step])],
        "voiced": [bool(k) for k in keep[::step]],
        "window_hz": c_info["window_hz"],
        "adjacent_windows": c_info["adjacent_windows"],
        "rise_st": round(float(c_info["rise_st"]), 3),
        "fall_st": round(float(c_info["fall_st"]), 3),
        "hop_s": round(float(hop_s * step), 4),
    }

    result: Dict[str, Any] = {
        **c_info,
        "median_hz": median_hz,
        "p10_hz": p10_hz,
        "p90_hz": p90_hz,
        "f0_min_hz": f0_min_hz,
        "f0_max_hz": f0_max_hz,
        "pitch_range_hz": round(pitch_range_hz, 3),
        "pitch_range_st": round(pitch_range_st, 3),
        "voiced_fraction": voiced_fraction,
        "max_pitch_jump_st": round(max_pitch_jump_st, 3),
        "pitch_slope_st_per_s": round(float(pitch_slope), 3) if pitch_slope is not None else None,
        "final_slope_st_per_s": round(float(final_slope), 3) if final_slope is not None else None,
        "pitch_contour": pitch_contour,
        "speaking_rate_wps": speaking_rate_wps,
        **energy_pause,
        "mean_voiced_probability": round(mean_prob, 4),
        "f0_uncertainty_score": round(f0_uncertainty_score, 4),
        "octave_error_risk": bool(max_pitch_jump_st >= 7.0),
        "f0_backend": backend,
        "estimated_only": True,
        "audio_pitch_modified": False,
        "pitch_normalization_applied": False,
    }
    result["factor_analysis"] = _build_factor_analysis(result, text=text)
    tag_info = classify_prosody_tags(result, text=text)
    result.update(
        suggested_tags=tag_info["suggested_tags"],
        prosody_tags=tag_info["prosody_tags"],
        tags_require_review=True,
        tag_status=tag_info["tag_status"],
        tag_evidence=tag_info["tag_evidence"],
    )
    return result


def analyze_pitch(
    wav,
    sr: int,
    *,
    text: Optional[str] = None,
    reference_hz: Optional[float] = None,
    speaker_similarity: Optional[float] = None,
    speaker_threshold: Optional[float] = None,
    source_stats: Optional[Mapping[str, Any]] = None,
    existing_flags: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """High-level prosody analysis API combining acoustic metrics, factor separation,
    and human-review-required suggested tags. Never modifies audio pitch."""
    summary = pitch_summary(wav, sr, text=text)
    if reference_hz and summary.get("median_hz"):
        summary["offset_st"] = float(12.0 * np.log2(summary["median_hz"] / reference_hz))
    else:
        summary["offset_st"] = None

    summary["factor_analysis"] = _build_factor_analysis(
        summary,
        text=text,
        reference_hz=reference_hz,
        speaker_similarity=speaker_similarity,
        speaker_threshold=speaker_threshold,
    )
    tag_info = classify_prosody_tags(
        summary,
        text=text,
        reference_hz=reference_hz,
        speaker_similarity=speaker_similarity,
        speaker_threshold=speaker_threshold,
        source_stats=source_stats,
        existing_flags=existing_flags,
    )
    summary.update(
        suggested_tags=tag_info["suggested_tags"],
        prosody_tags=tag_info["prosody_tags"],
        tags_require_review=True,
        tag_status=tag_info["tag_status"],
        tag_evidence=tag_info["tag_evidence"],
        legacy_prosody_tags=tag_info["legacy_prosody_tags"],
        measured_metrics={
            "duration_s": summary["duration_s"],
            "energy_median_db": summary["energy_median_db"],
            "energy_p10_db": summary["energy_p10_db"],
            "energy_p90_db": summary["energy_p90_db"],
            "energy_range_db": summary["energy_range_db"],
            "energy_peak_db": summary["energy_peak_db"],
            "energy_jump_db": summary["energy_jump_db"],
            "lead_silence_s": summary["lead_silence_s"],
            "tail_silence_s": summary["tail_silence_s"],
            "total_pause_s": summary["total_pause_s"],
            "max_pause_s": summary["max_pause_s"],
            "active_speech_s": summary["active_speech_s"],
        },
        estimated_metrics={
            "median_hz": summary["median_hz"],
            "p10_hz": summary["p10_hz"],
            "p90_hz": summary["p90_hz"],
            "pitch_range_st": summary["pitch_range_st"],
            "pitch_slope_st_per_s": summary["pitch_slope_st_per_s"],
            "final_slope_st_per_s": summary["final_slope_st_per_s"],
            "rise_st": summary["rise_st"],
            "fall_st": summary["fall_st"],
            "max_pitch_jump_st": summary["max_pitch_jump_st"],
            "voiced_fraction": summary["voiced_fraction"],
            "speaking_rate_wps": summary["speaking_rate_wps"],
            "speaking_rate_bursts_per_s": summary["speaking_rate_bursts_per_s"],
            "f0_uncertainty_score": summary["f0_uncertainty_score"],
            "f0_backend": summary["f0_backend"],
        },
    )
    return summary


def mark_pitch_drift(chunks, threshold_semitones=3):
    """Advisory model-pitch-drift check across generated TTS chunks.

    Never modifies audio waveforms or shifts pitch.
    """
    medians = [r["pitch"]["median_hz"] for r in chunks if r.get("pitch", {}).get("median_hz")]
    reference = float(np.median(medians)) if medians else None
    flagged_indices: List[int] = []
    for idx, row in enumerate(chunks):
        value = row.get("pitch", {}).get("median_hz")
        if reference and value:
            shift = float(12 * np.log2(value / reference))
            row["pitch_shift_from_document_median_semitones"] = shift
            if len(medians) > 1 and abs(shift) > threshold_semitones:
                row["warnings"].append("pitch_median_shift_listen_not_identity_proof")
                flagged_indices.append(idx)
    return {
        "document_median_hz": reference,
        "warning_threshold_semitones": threshold_semitones,
        "flagged_chunk_indices": flagged_indices,
        "advisory_only": True,
        "audio_pitch_modified": False,
        "pitch_normalization_applied": False,
        "factor_note": PROSODY_FACTOR_TAXONOMY["model_pitch_drift"],
    }


def _quantiles(values: Sequence[float]) -> Optional[Dict[str, float]]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return None
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": len(clean),
        "p10": round(float(np.quantile(arr, 0.10)), 3),
        "p50": round(float(np.quantile(arr, 0.50)), 3),
        "p90": round(float(np.quantile(arr, 0.90)), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def describe_recordings(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Per-source prosody summary (backwards-compatible + Section 9 suggestions).

    Evaluates each recording source relative to its own median F0 so different
    microphones/sessions are never conflated or flattened to one pitch.
    """
    report: Dict[str, Any] = {}
    for source in sorted({r["source"] for r in rows}):
        group = [r for r in rows if r["source"] == source]
        medians = [r["quality"]["median_hz"] for r in group if r.get("quality", {}).get("median_hz")]
        ref = float(np.median(medians)) if medians else None
        legacy_counts: collections.Counter = collections.Counter()
        suggested_counts: collections.Counter = collections.Counter()

        for row in group:
            q = row.setdefault("quality", {})
            flags = row.setdefault("flags", [])
            hz = q.get("median_hz")
            if hz and ref:
                q["offset_st"] = float(12 * np.log2(hz / ref))

            tag_info = classify_prosody_tags(
                q,
                text=row.get("text"),
                reference_hz=ref,
                speaker_similarity=row.get("speaker_similarity"),
                existing_flags=flags,
            )
            legacy_tags = tag_info["legacy_prosody_tags"]
            suggested_tags = tag_info["suggested_tags"]

            q["prosody"] = legacy_tags
            q["suggested_tags"] = suggested_tags
            q["tags_require_review"] = True
            q["tag_status"] = tag_info["tag_status"]
            q["factor_analysis"] = _build_factor_analysis(
                q,
                text=row.get("text"),
                reference_hz=ref,
                speaker_similarity=row.get("speaker_similarity"),
            )

            row["suggested_tags"] = suggested_tags
            row["prosody_tags"] = list(suggested_tags)
            row["tags_require_review"] = True

            flags.extend(t for t in legacy_tags if t not in flags)
            legacy_counts.update(legacy_tags)
            suggested_counts.update(suggested_tags)

        report[source] = dict(
            reference_hz=ref,
            clip_count=len(group),
            counts=dict(legacy_counts),
            suggested_tag_counts=dict(suggested_counts),
            quantiles={
                "median_hz": _quantiles(medians),
                "pitch_range_st": _quantiles(
                    [r["quality"].get("pitch_range_st") for r in group]
                ),
                "speaking_rate_wps": _quantiles(
                    [r["quality"].get("speaking_rate_wps") for r in group]
                ),
                "total_pause_s": _quantiles(
                    [r["quality"].get("total_pause_s") for r in group]
                ),
                "energy_range_db": _quantiles(
                    [r["quality"].get("energy_range_db") for r in group]
                ),
            },
            tags_require_review=True,
            audio_pitch_modified=False,
            pitch_normalization_applied=False,
        )
    return report


def _summarize_group(group: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    tag_counts: collections.Counter = collections.Counter()
    medians, ranges_st, rates, pauses, energy_ranges = [], [], [], [], []
    total_dur = 0.0
    for row in group:
        q = row.get("quality") or {}
        if row.get("duration") is not None:
            total_dur += float(row["duration"])
        elif q.get("duration_s") is not None:
            total_dur += float(q["duration_s"])
        medians.append(q.get("median_hz"))
        ranges_st.append(q.get("pitch_range_st"))
        rates.append(q.get("speaking_rate_wps"))
        pauses.append(q.get("total_pause_s"))
        energy_ranges.append(q.get("energy_range_db"))

        row_tags = (
            row.get("suggested_tags")
            or row.get("prosody_tags")
            or q.get("suggested_tags")
            or q.get("prosody")
            or []
        )
        for t in set(row_tags):
            tag_counts[t] += 1

    core_recommended = ("normal", "low", "high", "rise", "fall", "emphasis", "question", "exclamation")
    return {
        "clip_count": len(group),
        "total_duration_s": round(total_dur, 3),
        "quantiles": {
            "median_hz": _quantiles(medians),
            "pitch_range_st": _quantiles(ranges_st),
            "speaking_rate_wps": _quantiles(rates),
            "total_pause_s": _quantiles(pauses),
            "energy_range_db": _quantiles(energy_ranges),
        },
        "suggested_tag_counts": dict(sorted(tag_counts.items())),
        "missing_recommended_prosody_tags": sorted(set(core_recommended) - set(tag_counts)),
        "tags_require_review": True,
    }


def prosody_distribution_report(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Build per-source, per-split, and per-(source, split) prosody distribution reports."""
    by_source: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
    by_split: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
    by_source_split: Dict[str, Dict[str, List[Mapping[str, Any]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )

    for row in rows:
        src = str(row.get("source") or "unknown")
        split = str(row.get("split") or "unassigned")
        by_source[src].append(row)
        by_split[split].append(row)
        by_source_split[src][split].append(row)

    return {
        "total_clips": len(rows),
        "overall": _summarize_group(rows),
        "by_source": {s: _summarize_group(g) for s, g in sorted(by_source.items())},
        "by_split": {sp: _summarize_group(g) for sp, g in sorted(by_split.items())},
        "by_source_and_split": {
            s: {sp: _summarize_group(g) for sp, g in sorted(splits.items())}
            for s, splits in sorted(by_source_split.items())
        },
        "tags_require_review": True,
        "tag_status": "suggested_requires_human_review",
        "audio_pitch_modified": False,
        "pitch_normalization_applied": False,
        "factor_taxonomy": PROSODY_FACTOR_TAXONOMY,
    }


def _extract_row_tags(row: Mapping[str, Any]) -> List[str]:
    q = row.get("quality") or {}
    tags: List[str] = []
    for src in (
        row.get("prosody_tags"),
        row.get("suggested_tags"),
        q.get("suggested_tags"),
        q.get("prosody"),
    ):
        if isinstance(src, (list, tuple, set)):
            for t in src:
                ts = str(t).strip()
                if ts and ts not in tags:
                    tags.append(ts)
    if row.get("emotion_tokens") and "exclamation" not in tags:
        tags.append("exclamation")
    return tags


def compute_training_sample_weights(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_repeat: float = 3.0,
    min_weight: float = 1.0,
    tag_weights: Optional[Mapping[str, float]] = None,
    split: str = "train",
    strict_train_only: bool = True,
) -> Dict[str, Any]:
    """Compute bounded per-sample training weights for train-only weighted/balanced sampling.

    - Strictly refuses non-train splits (validation/heldout must NEVER be reweighted).
    - Keeps every weight bounded within ``[min_weight, max_repeat]``.
    - Never amplifies clips tagged ``pitch_uncertain`` or ``speaker_uncertain``.
    - Inverse-frequency balances underrepresented prosody categories unless explicit
      ``tag_weights`` are supplied.
    """
    if strict_train_only:
        if str(split).lower() != "train":
            raise ValueError(
                f"Prosody sample reweighting is strictly limited to split='train', got split={split!r}"
            )
        for row in rows:
            row_split = row.get("split")
            if row_split is not None and str(row_split).lower() != "train":
                raise ValueError(
                    f"Refusing to compute prosody training weights for non-train row split={row_split!r}; "
                    "validation and heldout distributions must remain untouched."
                )

    min_w = float(min_weight)
    max_w = float(max_repeat)
    if not (math.isfinite(min_w) and math.isfinite(max_w) and min_w > 0 and max_w >= min_w):
        raise ValueError(f"Invalid weight bounds: min_weight={min_weight}, max_repeat={max_repeat}")

    n = len(rows)
    if n == 0:
        return {
            "weights": [],
            "max_repeat": max_w,
            "min_weight": min_w,
            "effective_max_ratio": 1.0,
            "split": "train",
            "train_only_enforced": bool(strict_train_only),
            "tags_require_review": True,
            "tag_counts": {},
            "per_sample_reasons": [],
        }

    row_tags_list = [_extract_row_tags(r) for r in rows]
    tag_counts: collections.Counter = collections.Counter(t for tags in row_tags_list for t in tags)

    # Compute bounded per-tag multipliers: inverse-sqrt frequency relative to median count
    computed_tag_mult: Dict[str, float] = {}
    boostable_counts = [tag_counts[t] for t in _BOOSTABLE_TRAIN_TAGS if tag_counts[t] > 0]
    ref_count = float(np.median(boostable_counts)) if boostable_counts else float(n)
    # Also consider total n so rare expressive clips in a mostly-normal corpus get bounded boost
    anchor_count = max(ref_count, n * 0.25)

    for tag in _BOOSTABLE_TRAIN_TAGS:
        if tag_weights and tag in tag_weights:
            computed_tag_mult[tag] = float(np.clip(float(tag_weights[tag]), min_w, max_w))
        elif tag_counts[tag] > 0:
            raw = math.sqrt(anchor_count / float(tag_counts[tag]))
            computed_tag_mult[tag] = float(np.clip(raw, min_w, max_w))

    if tag_weights:
        for tag, mult in tag_weights.items():
            if tag not in _UNCERTAIN_TAGS:
                computed_tag_mult[tag] = float(np.clip(float(mult), min_w, max_w))

    weights: List[float] = []
    reasons: List[str] = []
    for tags in row_tags_list:
        tag_set = set(tags)
        if tag_set & _UNCERTAIN_TAGS:
            weights.append(round(min_w, 4))
            reasons.append("clamped_uncertain:" + ",".join(sorted(tag_set & _UNCERTAIN_TAGS)))
            continue
        best_w = min_w
        best_tag = "baseline"
        for t in tags:
            cand_w = computed_tag_mult.get(t, min_w)
            if cand_w > best_w:
                best_w = cand_w
                best_tag = t
        clamped = float(np.clip(best_w, min_w, max_w))
        weights.append(round(clamped, 4))
        reasons.append(best_tag)

    actual_min = min(weights)
    actual_max = max(weights)
    return {
        "weights": weights,
        "max_repeat": max_w,
        "min_weight": min_w,
        "effective_max_ratio": round(float(actual_max / max(actual_min, 1e-9)), 4),
        "split": "train",
        "train_only_enforced": bool(strict_train_only),
        "tags_require_review": True,
        "tag_counts": dict(sorted(tag_counts.items())),
        "tag_multipliers": {k: round(v, 4) for k, v in sorted(computed_tag_mult.items())},
        "per_sample_reasons": reasons,
    }
