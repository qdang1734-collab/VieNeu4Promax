"""Notebook-native human review UI for VieNeu 4Promax (ipywidgets + headless controller).

Designed for Google Colab and local Jupyter notebooks without public Gradio sharing,
public URLs, tunnels, or external services. All core review logic, filtering,
decision persistence, fingerprint validation, and disconnect recovery live in
:class:`ColabReviewController` so they remain importable and testable even when
``ipywidgets``, ``IPython``, ``soundfile``, or ``matplotlib`` are not installed.

Strict human-review contract:
- Every approval requires a single explicit human action with all four checks
  (``transcript_ok``, ``speaker_ok``, ``audio_ok``, ``boundary_ok``), non-empty
  ``reviewer``, non-empty ``note``, non-empty ``corrected_text``, zero
  ``hard_errors``, and an intact audio SHA-256 + row fingerprint.
- Auto-batch-approve is strictly forbidden.
"""
from __future__ import annotations

import html
import io
import json
import math
import shutil
import struct
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is standard in this workspace
    np = None  # type: ignore[assignment]

try:
    import soundfile as sf
except ImportError:
    sf = None  # type: ignore[assignment]

from common import (
    DATA,
    HOME,
    PROJECT,
    digest,
    fingerprint,
    recording_paths,
    reviewed,
    write_json,
)

ALLOW_PUBLIC_SHARE = False
ALLOW_AUTO_BATCH_APPROVE = False

STANDARD_TAG_FILTERS: Tuple[str, ...] = (
    "all",
    "english",
    "foreign_name",
    "low",
    "high",
    "emphasis",
    "normal",
    "rise",
    "fall",
    "fast",
    "slow",
    "question",
    "exclamation",
    "dialogue",
    "narration",
    "pitch_uncertain",
    "speaker_uncertain",
    "listen_pitch_jump",
    "check_level_change",
    "check_names_and_english",
    "speaker_outlier_investigate",
)

WARNING_CATEGORY_FILTERS: Tuple[str, ...] = (
    "all",
    "any_warning",
    "noise",
    "clipping",
    "mic",
    "speaker",
    "hard_errors",
)

STATUS_FILTERS: Tuple[str, ...] = (
    "pending",
    "all",
    "approve",
    "reject",
    "skip",
    "recut_suggested",
    "superseded",
    "stale",
    "unapproved",
)

_LOCK = threading.Lock()


def format_timestamp(seconds: Optional[float]) -> str:
    """Format seconds as HH:MM:SS.ss (or MM:SS.ss when under 1 hour)."""
    if seconds is None or not math.isfinite(float(seconds)):
        return "00:00.00"
    sec = max(0.0, float(seconds))
    hours = int(sec // 3600)
    minutes = int((sec % 3600) // 60)
    rem = sec % 60.0
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{rem:05.2f}"
    return f"{minutes:02d}:{rem:05.2f}"


def row_tags(row: Dict[str, Any]) -> List[str]:
    """Collect deduplicated review/prosody/suggested tags from a queue row."""
    seen: List[str] = []

    def _add(items: Any) -> None:
        if isinstance(items, str):
            items = [items]
        if isinstance(items, (list, tuple, set)):
            for item in items:
                tag = str(item).strip()
                if tag and tag not in seen:
                    seen.append(tag)

    _add(row.get("flags"))
    _add(row.get("tags"))
    _add(row.get("prosody_tags"))
    _add(row.get("suggested_tags"))
    quality = row.get("quality") or {}
    if isinstance(quality, dict):
        _add(quality.get("prosody"))
        _add(quality.get("suggested_tags"))
    prosody = row.get("prosody") or {}
    if isinstance(prosody, dict):
        _add(prosody.get("tags"))
        _add(prosody.get("suggested_tags"))
    return seen


def row_suggested_tags(row: Dict[str, Any]) -> List[str]:
    """Return suggested prosody/category tags explicitly requiring human review."""
    seen: List[str] = []
    sources = (
        row.get("suggested_tags"),
        row.get("prosody_tags"),
        (row.get("quality") or {}).get("prosody") if isinstance(row.get("quality"), dict) else None,
        (row.get("prosody") or {}).get("suggested_tags") if isinstance(row.get("prosody"), dict) else None,
    )
    for src in sources:
        if isinstance(src, (list, tuple, set)):
            for item in src:
                tag = str(item).strip()
                if tag and tag not in seen:
                    seen.append(tag)
    return seen


def categorize_warnings(row: Dict[str, Any]) -> Dict[str, Any]:
    """Group warnings into noise, clipping, mic, speaker, and hard_errors."""
    noise: List[str] = []
    clipping: List[str] = []
    mic: List[str] = []
    speaker: List[str] = []
    hard_errors = [str(e) for e in (row.get("hard_errors") or []) if str(e).strip()]

    def _push(bucket: List[str], msg: str) -> None:
        if msg and msg not in bucket:
            bucket.append(msg)

    raw_flags: List[str] = []
    for key in ("flags", "warnings"):
        for item in row.get(key) or []:
            s = str(item).strip()
            if s and s not in raw_flags:
                raw_flags.append(s)

    for item in row.get("noise_warnings") or []:
        _push(noise, str(item))
    for item in row.get("clipping_warnings") or []:
        _push(clipping, str(item))
    for item in row.get("mic_warnings") or []:
        _push(mic, str(item))
    for item in row.get("speaker_warnings") or []:
        _push(speaker, str(item))

    for flag in raw_flags + hard_errors:
        low = flag.casefold()
        if any(
            k in low
            for k in (
                "noise",
                "music",
                "reverb",
                "overlap",
                "long_silence",
                "near_silent",
                "snr",
                "continuous_speech",
            )
        ):
            _push(noise, flag)
        if any(k in low for k in ("clip", "cut_boundary", "cut_start", "cut_end", "peak")):
            _push(clipping, flag)
        if any(k in low for k in ("mic", "spectral", "bandwidth", "hum", "dc_offset", "sample_rate", "level_change")):
            _push(mic, flag)
        if any(k in low for k in ("speaker", "pitch_jump", "cluster", "outlier")):
            _push(speaker, flag)

    quality = row.get("quality") or {}
    diagnostics = row.get("diagnostics") or {}
    measured = diagnostics.get("measured") if isinstance(diagnostics, dict) else {}
    estimated = diagnostics.get("estimated") if isinstance(diagnostics, dict) else {}
    if not isinstance(measured, dict):
        measured = {}
    if not isinstance(estimated, dict):
        estimated = {}

    clipped_frac = measured.get(
        "clipping_rate",
        measured.get("clipped_fraction", quality.get("clipping_rate", quality.get("clipped_fraction"))),
    )
    if isinstance(clipped_frac, (int, float)) and clipped_frac > 0.0:
        _push(clipping, f"clipping_rate={clipped_frac:.4f}")
    clipped_count = measured.get("clipping_count", quality.get("clipping_count"))
    if isinstance(clipped_count, int) and clipped_count > 0:
        _push(clipping, f"clipping_count={clipped_count}")
    peak = measured.get("peak", quality.get("peak"))
    if isinstance(peak, (int, float)) and peak >= 0.99:
        _push(clipping, f"high_peak={peak:.3f}")

    contrast_db = estimated.get("contrast_db", quality.get("contrast_db"))
    if isinstance(contrast_db, (int, float)) and contrast_db < 12.0:
        _push(noise, f"low_speech_contrast={contrast_db:.1f}dB (estimated)")
    dyn_range = estimated.get("dynamic_range_db", quality.get("dynamic_range_db"))
    if isinstance(dyn_range, (int, float)) and dyn_range < 12.0:
        _push(noise, f"low_dynamic_range={dyn_range:.1f}dB (estimated)")
    noise_floor = estimated.get("noise_floor_db", quality.get("floor_db"))
    if isinstance(noise_floor, (int, float)) and noise_floor > -35.0:
        _push(noise, f"elevated_noise_floor={noise_floor:.1f}dB (estimated)")
    silence_frac = measured.get("silence_fraction", quality.get("silence_fraction"))
    if isinstance(silence_frac, (int, float)) and silence_frac > 0.3:
        _push(noise, f"high_silence_fraction={silence_frac:.2f}")
    reverb_ind = estimated.get("reverb_suspected", estimated.get("reverb_risk"))
    if reverb_ind in ("high", "medium", True):
        _push(noise, f"reverb_suspected={reverb_ind} (estimated)")
    music_ind = estimated.get("background_music_suspected", estimated.get("music_risk"))
    if music_ind in ("high", "medium", True):
        _push(noise, f"background_music_suspected={music_ind} (estimated)")
    overlap_ind = estimated.get("overlap_speech_suspected", estimated.get("overlap_risk"))
    if overlap_ind in ("high", "medium", True):
        _push(noise, f"overlap_speech_suspected={overlap_ind} (estimated)")

    level_range = measured.get(
        "intra_utterance_level_range_db",
        measured.get("level_range_db", quality.get("intra_utterance_level_range_db", quality.get("level_range_db"))),
    )
    if isinstance(level_range, (int, float)) and level_range > 15.0:
        _push(mic, f"intra_utterance_level_range_db={level_range:.1f}dB")
    centroid = measured.get("spectral_centroid_hz", quality.get("spectral_centroid_hz"))
    if isinstance(centroid, (int, float)) and (centroid < 600.0 or centroid > 4500.0):
        _push(mic, f"unusual_spectral_centroid={centroid:.0f}Hz")

    sim = row.get("speaker_similarity")
    if sim is None and "speaker_embedding_missing" in raw_flags:
        _push(speaker, "speaker_embedding_missing")
    elif isinstance(sim, (int, float)) and sim < 0.72:
        _push(speaker, f"low_speaker_similarity={sim:.3f} (investigate, not identity proof)")

    all_warnings: List[str] = []
    for bucket in (hard_errors, noise, clipping, mic, speaker):
        for item in bucket:
            if item not in all_warnings:
                all_warnings.append(item)

    return {
        "noise": noise,
        "clipping": clipping,
        "mic": mic,
        "speaker": speaker,
        "hard_errors": hard_errors,
        "suggested_tags": row_suggested_tags(row),
        "tags_require_review": bool(row.get("tags_require_review", True)),
        "all_warnings": all_warnings,
    }


def text_pipeline_preview(text: str, row: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return 4-stage display/spoken/normalized/phonemes preview when available."""
    display_text = text or ""
    spoken_text = display_text
    normalized_text = display_text
    phonemes: Optional[str] = None
    unapproved_matches: List[Any] = []
    dict_fingerprint: Optional[str] = None
    dict_version: Optional[str] = None
    notes: List[str] = []

    try:
        import text_pipeline as tp  # type: ignore

        if hasattr(tp, "prepare_text_stages"):
            info = tp.prepare_text_stages(display_text, require_phonemes=False)
            if isinstance(info, dict):
                spoken_text = info.get("spoken_text", spoken_text)
                normalized_text = info.get("normalized_text", spoken_text)
                phonemes = info.get("phonemes", info.get("phones_for_text"))
                unapproved_matches = list(info.get("unapproved_matches") or [])
                dict_fingerprint = info.get("pronunciation_dict_fingerprint")
                dict_version = info.get("pronunciation_dict_version")
                if info.get("sea_g2p_available") is False:
                    notes.append("sea_g2p chưa được cài đặt trong môi trường hiện tại (phonemes chưa tạo được).")
        elif hasattr(tp, "analyze_text"):
            info = tp.analyze_text(display_text)
            if isinstance(info, dict):
                spoken_text = info.get("spoken_text", spoken_text)
                normalized_text = info.get("normalized_text", spoken_text)
                phonemes = info.get("phonemes", info.get("phones"))
                if info.get("phonemizer_note"):
                    notes.append(str(info["phonemizer_note"]))
        else:
            if hasattr(tp, "spoken_form"):
                spoken_text = tp.spoken_form(display_text)
                normalized_text = spoken_text
            if hasattr(tp, "normalize_text"):
                normalized_text = tp.normalize_text(spoken_text)

        if phonemes is None and display_text.strip() and hasattr(tp, "phones_for_text") and not any("sea_g2p" in n for n in notes):
            try:
                phonemes = tp.phones_for_text(display_text)
            except Exception as exc:
                notes.append(f"Phonemizer unavailable: {type(exc).__name__}: {exc}")
    except Exception as exc:
        notes.append(f"text_pipeline preview fallback: {type(exc).__name__}: {exc}")

    if row is not None and display_text.strip() == str(row.get("text", "")).strip():
        if spoken_text == display_text and row.get("spoken_text"):
            spoken_text = str(row["spoken_text"])
        if normalized_text == spoken_text and row.get("normalized_text"):
            normalized_text = str(row["normalized_text"])
        if phonemes is None and row.get("phones"):
            phonemes = str(row["phones"])

    return {
        "display_text": display_text,
        "spoken_text": spoken_text,
        "normalized_text": normalized_text,
        "phonemes": phonemes,
        "unapproved_matches": unapproved_matches,
        "pronunciation_dict_fingerprint": dict_fingerprint,
        "pronunciation_dict_version": dict_version,
        "notes": notes,
    }


def _read_wav_stdlib(path: Path, start_s: Optional[float] = None, end_s: Optional[float] = None) -> Tuple[List[float], int, float]:
    """Read mono float samples [-1, 1] from a PCM WAV file using stdlib wave."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        total_frames = wf.getnframes()
        total_dur = total_frames / float(sr) if sr else 0.0
        start_frame = 0 if start_s is None else max(0, min(total_frames, int(round(start_s * sr))))
        end_frame = total_frames if end_s is None else max(start_frame, min(total_frames, int(round(end_s * sr))))
        wf.setpos(start_frame)
        raw = wf.readframes(end_frame - start_frame)

    if not raw:
        return [], sr, total_dur

    if sw == 1:
        samples = [(b - 128) / 128.0 for b in raw]
    elif sw == 2:
        count = len(raw) // 2
        samples = [v / 32768.0 for v in struct.unpack(f"<{count}h", raw)]
    elif sw == 3:
        samples = []
        for idx in range(0, len(raw), 3):
            b0, b1, b2 = raw[idx], raw[idx + 1], raw[idx + 2]
            val = b0 | (b1 << 8) | (b2 << 16)
            if val & 0x800000:
                val -= 0x1000000
            samples.append(val / 8388608.0)
    elif sw == 4:
        count = len(raw) // 4
        samples = [v / 2147483648.0 for v in struct.unpack(f"<{count}i", raw)]
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")

    if nch > 1:
        mono = [
            sum(samples[i : i + nch]) / float(nch)
            for i in range(0, len(samples) - nch + 1, nch)
        ]
    else:
        mono = samples
    return mono, sr, total_dur


def _write_wav_pcm16(path: Path, samples: Sequence[float], sr: int) -> None:
    """Write mono 16-bit PCM WAV (universally playable in Colab/HTML5 browsers)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if sf is not None and np is not None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        arr = np.clip(arr, -1.0, 1.0)
        sf.write(str(path), arr, int(sr), subtype="PCM_16")
        return

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        ints = [max(-32768, min(32767, int(round(float(x) * 32767.0)))) for x in samples]
        wf.writeframes(struct.pack(f"<{len(ints)}h", *ints))


def read_audio_mono(path: Path) -> Tuple[Any, int]:
    """Read mono float32 waveform and sample rate with stdlib WAV fallback."""
    path = Path(path)
    if sf is not None:
        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return wav.mean(axis=1), int(sr)
    if path.suffix.lower() == ".wav":
        mono, sr, _ = _read_wav_stdlib(path)
        if np is not None:
            return np.asarray(mono, dtype=np.float32), sr
        return mono, sr
    raise ImportError(
        f"soundfile is required to decode {path.suffix} audio ({path.name})."
    )


def compute_pitch_volume_data(
    row: Dict[str, Any],
    wav: Optional[Sequence[float]] = None,
    sr: Optional[int] = None,
    hop_s: float = 0.02,
) -> Dict[str, Any]:
    """Compute pitch & volume time-series and summary stats for plotting/inspection."""
    quality = row.get("quality") or {}
    pitch_block = row.get("pitch") or {}
    prosody_block = row.get("prosody") or {}
    diagnostics = row.get("diagnostics") or {}
    measured = diagnostics.get("measured") if isinstance(diagnostics, dict) else {}
    if not isinstance(measured, dict):
        measured = {}

    times_s: List[float] = []
    volume_db: List[float] = []

    if wav is not None and sr and len(wav) > 0:
        hop = max(1, int(round(sr * hop_s)))
        if np is not None:
            arr = np.asarray(wav, dtype=np.float32).reshape(-1)
            n_frames = len(arr) // hop
            if n_frames > 0:
                frames = arr[: n_frames * hop].reshape(n_frames, hop)
                rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
                db = 20.0 * np.log10(np.maximum(rms, 1e-6))
                times_s = [round((i + 0.5) * hop / float(sr), 4) for i in range(n_frames)]
                volume_db = [round(float(v), 2) for v in db]
        else:
            n_frames = len(wav) // hop
            for i in range(n_frames):
                seg = wav[i * hop : (i + 1) * hop]
                rms = math.sqrt(sum(float(v) * float(v) for v in seg) / len(seg) + 1e-12)
                times_s.append(round((i + 0.5) * hop / float(sr), 4))
                volume_db.append(round(20.0 * math.log10(max(rms, 1e-6)), 2))
    else:
        pre = (
            quality.get("energy_contour")
            or measured.get("energy_contour")
            or prosody_block.get("energy_contour")
            or pitch_block.get("energy_contour")
        )
        if isinstance(pre, dict):
            pre_t = pre.get("times_s") or []
            pre_db = pre.get("rms_db") or pre.get("db") or []
            for t_val, db_val in zip(pre_t, pre_db):
                if t_val is not None and db_val is not None and math.isfinite(float(db_val)):
                    times_s.append(float(t_val))
                    volume_db.append(float(db_val))
        elif isinstance(pre, list) and pre:
            if isinstance(pre[0], (list, tuple)) and len(pre[0]) >= 2:
                times_s = [float(p[0]) for p in pre]
                volume_db = [float(p[1]) for p in pre]
            elif isinstance(pre[0], (int, float)):
                dur = float(row.get("duration") or max(0.0, float(row.get("end", 0)) - float(row.get("start", 0))))
                step = dur / max(1, len(pre))
                times_s = [round((i + 0.5) * step, 4) for i in range(len(pre))]
                volume_db = [float(v) for v in pre]

    pitch_times_s: List[float] = []
    pitch_hz: List[float] = []
    contour = (
        quality.get("pitch_contour")
        or pitch_block.get("pitch_contour")
        or prosody_block.get("pitch_contour")
    )
    if isinstance(contour, dict) and contour.get("times_s") and contour.get("f0_hz"):
        for t_val, hz_val in zip(contour["times_s"], contour["f0_hz"]):
            if t_val is not None and hz_val is not None and math.isfinite(float(hz_val)):
                pitch_times_s.append(round(float(t_val), 4))
                pitch_hz.append(round(float(hz_val), 2))

    if not pitch_hz:
        window_hz = (
            quality.get("window_hz")
            or pitch_block.get("window_hz")
            or prosody_block.get("window_hz")
            or (contour.get("window_hz") if isinstance(contour, dict) else None)
        )
        if isinstance(window_hz, list) and window_hz:
            # In pitch.py, window_hz stores (frame_index_at_20ms_hop, median_hz)
            for item in window_hz:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    frame_idx, hz = item[0], item[1]
                    if hz is not None and math.isfinite(float(hz)):
                        pitch_times_s.append(round(float(frame_idx) * 0.02, 4))
                        pitch_hz.append(round(float(hz), 2))
        elif isinstance(contour, list) and contour:
            for idx, item in enumerate(contour):
                if isinstance(item, dict) and item.get("hz") is not None:
                    pitch_times_s.append(float(item.get("t", idx * 0.02)))
                    pitch_hz.append(float(item["hz"]))
                elif isinstance(item, (list, tuple)) and len(item) >= 2 and item[1] is not None:
                    pitch_times_s.append(float(item[0]))
                    pitch_hz.append(float(item[1]))

    def _pick(*keys: str) -> Optional[float]:
        for src in (quality, pitch_block, prosody_block, measured):
            if isinstance(src, dict):
                for k in keys:
                    v = src.get(k)
                    if isinstance(v, (int, float)) and math.isfinite(float(v)):
                        return float(v)
        return None

    return {
        "times_s": times_s,
        "volume_db": volume_db,
        "pitch_times_s": pitch_times_s,
        "pitch_hz": pitch_hz,
        "median_hz": _pick("median_hz", "f0_median_hz"),
        "p10_hz": _pick("p10_hz", "f0_p10_hz"),
        "p90_hz": _pick("p90_hz", "f0_p90_hz"),
        "rise_st": _pick("rise_st"),
        "fall_st": _pick("fall_st"),
        "offset_st": _pick("offset_st"),
        "speech_db": _pick("speech_db", "speech_loudness_db"),
        "floor_db": _pick("floor_db", "noise_floor_db"),
        "level_range_db": _pick("level_range_db", "dynamic_range_db"),
        "duration_s": float(row.get("duration") or max(0.0, float(row.get("end", 0)) - float(row.get("start", 0)))),
        "estimated_pitch_only": True,
    }


def render_pitch_volume_plot(plot_data: Dict[str, Any], title: str = "") -> Optional[bytes]:
    """Render pitch & volume chart to PNG bytes via matplotlib Agg (thread-safe)."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError:
        return None

    fig = Figure(figsize=(8.0, 3.6), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax_pitch = fig.add_subplot(2, 1, 1)
    ax_vol = fig.add_subplot(2, 1, 2, sharex=ax_pitch)

    if title:
        fig.suptitle(title, fontsize=10)

    pt = plot_data.get("pitch_times_s") or []
    ph = plot_data.get("pitch_hz") or []
    if pt and ph:
        ax_pitch.plot(pt, ph, marker="o", markersize=3, linewidth=1.4, color="#1f77b4", label="F0 (Hz)")
    if plot_data.get("median_hz") is not None:
        ax_pitch.axhline(plot_data["median_hz"], color="#ff7f0e", linestyle="--", linewidth=1.0, label=f"Median {plot_data['median_hz']:.1f} Hz")
    if plot_data.get("p10_hz") is not None and plot_data.get("p90_hz") is not None:
        ax_pitch.axhspan(plot_data["p10_hz"], plot_data["p90_hz"], color="#1f77b4", alpha=0.10)
    if not pt and plot_data.get("median_hz") is None:
        ax_pitch.text(0.5, 0.5, "Không có dữ liệu F0 (pitch_uncertain)", ha="center", va="center", transform=ax_pitch.transAxes, fontsize=9)
    ax_pitch.set_ylabel("Pitch (Hz)", fontsize=9)
    ax_pitch.grid(True, alpha=0.25)
    if pt or plot_data.get("median_hz") is not None:
        ax_pitch.legend(loc="upper right", fontsize=8)

    vt = plot_data.get("times_s") or []
    vd = plot_data.get("volume_db") or []
    if vt and vd:
        ax_vol.plot(vt, vd, linewidth=1.2, color="#2ca02c", label="Volume (dB)")
    else:
        ax_vol.text(0.5, 0.5, "Không có đường âm lượng", ha="center", va="center", transform=ax_vol.transAxes, fontsize=9)
    if plot_data.get("speech_db") is not None:
        ax_vol.axhline(plot_data["speech_db"], color="#d62728", linestyle=":", linewidth=1.0, label=f"Speech {plot_data['speech_db']:.1f} dB")
    if plot_data.get("floor_db") is not None:
        ax_vol.axhline(plot_data["floor_db"], color="#7f7f7f", linestyle="--", linewidth=1.0, label=f"Floor {plot_data['floor_db']:.1f} dB")
    ax_vol.set_ylabel("Volume (dB)", fontsize=9)
    ax_vol.set_xlabel("Thời gian trong clip (giây)", fontsize=9)
    ax_vol.grid(True, alpha=0.25)
    if vt or plot_data.get("speech_db") is not None:
        ax_vol.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    buf = io.BytesIO()
    canvas.print_png(buf)
    return buf.getvalue()


def render_pitch_volume_svg(plot_data: Dict[str, Any], title: str = "") -> str:
    """Pure-Python SVG fallback chart when matplotlib is unavailable."""
    w, h = 680, 210
    vt = plot_data.get("times_s") or []
    vd = plot_data.get("volume_db") or []
    pt = plot_data.get("pitch_times_s") or []
    ph = plot_data.get("pitch_hz") or []
    dur = max(0.1, float(plot_data.get("duration_s") or (max(vt + pt) if (vt or pt) else 1.0)))

    def _polyline(xs: List[float], ys: List[float], y_min: float, y_max: float, top: float, height: float, color: str) -> str:
        if not xs or not ys:
            return ""
        span = max(1e-6, y_max - y_min)
        pts = []
        for x, y in zip(xs, ys):
            px = 48.0 + (min(dur, max(0.0, x)) / dur) * (w - 64.0)
            py = top + height - ((min(y_max, max(y_min, y)) - y_min) / span) * height
            pts.append(f"{px:.1f},{py:.1f}")
        return f'<polyline fill="none" stroke="{color}" stroke-width="1.6" points="{" ".join(pts)}" />'

    pitch_min = min(ph) * 0.9 if ph else 60.0
    pitch_max = max(ph) * 1.1 if ph else 360.0
    vol_min = min(vd) - 3.0 if vd else -65.0
    vol_max = max(vd) + 3.0 if vd else 0.0
    pitch_poly = _polyline(pt, ph, pitch_min, pitch_max, 26.0, 68.0, "#1f77b4")
    vol_poly = _polyline(vt, vd, vol_min, vol_max, 118.0, 68.0, "#2ca02c")
    safe_title = html.escape(title or "Pitch & Volume")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'style="background:#fafafa;border:1px solid #ddd;border-radius:4px;">'
        f'<text x="10" y="16" font-size="11" fill="#222">{safe_title}</text>'
        f'<rect x="48" y="26" width="{w - 64}" height="68" fill="#fff" stroke="#e5e5e5"/>'
        f'<text x="6" y="62" font-size="10" fill="#1f77b4">Pitch</text>{pitch_poly}'
        f'<rect x="48" y="118" width="{w - 64}" height="68" fill="#fff" stroke="#e5e5e5"/>'
        f'<text x="6" y="156" font-size="10" fill="#2ca02c">Vol dB</text>{vol_poly}'
        f'<text x="{w - 140}" y="202" font-size="10" fill="#555">0.0s – {dur:.2f}s</text>'
        f"</svg>"
    )


class ColabReviewController:
    """Headless state & persistence engine for human clip review.

    Persists every review action immediately to ``decisions.json`` and UI cursor
    preferences to ``review_session.json`` so Colab disconnects never lose work.
    """

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        context_dir: Optional[Path] = None,
        recordings: Optional[Dict[str, Path]] = None,
        restore_session: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir).resolve() if data_dir is not None else DATA.resolve()
        self.context_dir = (
            Path(context_dir).resolve()
            if context_dir is not None
            else (HOME / "review_context").resolve()
        )
        self._recordings_override = (
            {str(k): Path(v) for k, v in recordings.items()} if recordings is not None else None
        )
        self.queue_path = self.data_dir / "queue.json"
        self.decisions_path = self.data_dir / "decisions.json"
        self.release_path = self.data_dir / "release.json"
        self.session_path = self.data_dir / "review_session.json"

        self.reviewer: str = ""
        self.context_sec: float = 3.0
        self.filters: Dict[str, Any] = {
            "tag": "all",
            "warning_category": "all",
            "status": "pending",
            "source": "all",
            "search": "",
        }
        self.current_file_name: Optional[str] = None
        self._queue: List[Dict[str, Any]] = []
        self._by_name: Dict[str, Dict[str, Any]] = {}
        self._decisions: Dict[str, Dict[str, Any]] = {}

        self.reload(restore_session=restore_session)

    # ------------------------------------------------------------------
    # Explicit prohibition of auto-batch-approve
    # ------------------------------------------------------------------
    def batch_approve(self, *args: Any, **kwargs: Any) -> None:
        """Always forbidden: every clip must be individually reviewed by a human."""
        raise PermissionError(
            "Auto-batch-approve is strictly forbidden. Every clip must be reviewed "
            "and approved individually by a human listener."
        )

    def auto_approve(self, *args: Any, **kwargs: Any) -> None:
        """Always forbidden: machine signals never substitute for human approval."""
        raise PermissionError(
            "Auto-approve is strictly forbidden. Human listening review is required."
        )

    # ------------------------------------------------------------------
    # State loading & disconnect recovery
    # ------------------------------------------------------------------
    def reload(self, restore_session: bool = False) -> None:
        """Reload queue.json, decisions.json, and optionally review_session.json."""
        if self.queue_path.exists():
            self._queue = json.loads(self.queue_path.read_text(encoding="utf-8"))
        else:
            self._queue = []
        self._by_name = {r["file_name"]: r for r in self._queue}

        if self.decisions_path.exists():
            self._decisions = json.loads(self.decisions_path.read_text(encoding="utf-8"))
        else:
            self._decisions = {}

        if restore_session and self.session_path.exists():
            try:
                saved = json.loads(self.session_path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    self.reviewer = str(saved.get("reviewer", self.reviewer))
                    if isinstance(saved.get("context_sec"), (int, float)):
                        self.context_sec = max(0.5, min(15.0, float(saved["context_sec"])))
                    saved_filters = saved.get("filters")
                    if isinstance(saved_filters, dict):
                        for key in self.filters:
                            if key in saved_filters:
                                self.filters[key] = saved_filters[key]
                    saved_clip = saved.get("current_file_name")
                    if isinstance(saved_clip, str) and saved_clip in self._by_name:
                        self.current_file_name = saved_clip
            except Exception:
                # Corrupt session UI hint never blocks recovery from decisions.json
                pass

        visible = self.filter_rows(**self.filters)
        visible_names = [r["file_name"] for r in visible]
        if self.current_file_name not in visible_names:
            self.current_file_name = visible_names[0] if visible_names else None

    def _save_session(self) -> None:
        if not self.data_dir.exists():
            return
        payload = {
            "reviewer": self.reviewer,
            "context_sec": self.context_sec,
            "filters": dict(self.filters),
            "current_file_name": self.current_file_name,
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        write_json(self.session_path, payload)

    @property
    def is_frozen(self) -> bool:
        return self.release_path.exists()

    @property
    def queue(self) -> List[Dict[str, Any]]:
        return list(self._queue)

    @property
    def decisions(self) -> Dict[str, Dict[str, Any]]:
        return dict(self._decisions)

    def get_row(self, file_name: str) -> Dict[str, Any]:
        if file_name not in self._by_name:
            raise KeyError(f"Unknown clip in queue: {file_name}")
        return self._by_name[file_name]

    def get_decision(self, file_name: str) -> Dict[str, Any]:
        return dict(self._decisions.get(file_name, {}))

    def get_recordings(self) -> Dict[str, Path]:
        if self._recordings_override is not None:
            return dict(self._recordings_override)
        try:
            return recording_paths(data_dir=self.data_dir)
        except TypeError:
            manifest = self.data_dir / "recordings.json"
            if manifest.exists():
                return {k: Path(v) for k, v in json.loads(manifest.read_text(encoding="utf-8")).items()}
            return recording_paths()

    def resolve_clip_audio_path(self, row: Dict[str, Any]) -> Path:
        """Resolve clip audio strictly within approved raw_audio directories."""
        allowed_parents = {
            (self.data_dir / "raw_audio").resolve(),
            (DATA / "raw_audio").resolve(),
            (PROJECT / "dataset/raw_audio").resolve(),
        }
        raw_ref = row.get("audio_path")
        if raw_ref:
            candidate = Path(raw_ref).resolve()
        else:
            local_candidate = (self.data_dir / "raw_audio" / row["file_name"]).resolve()
            candidate = (
                local_candidate
                if local_candidate.exists()
                else (PROJECT / "dataset/raw_audio" / row["file_name"]).resolve()
            )
        if candidate.parent not in allowed_parents:
            raise ValueError(f"Audio path outside approved directories: {candidate}")
        return candidate

    def row_status(self, row: Dict[str, Any]) -> str:
        """Determine effective review status with strict fingerprint enforcement."""
        dec = self._decisions.get(row["file_name"])
        if not dec:
            return "pending"
        state = dec.get("decision", "pending")
        if state == "superseded":
            return "superseded"
        expected_fp = fingerprint(row)
        if dec.get("fingerprint") != expected_fp:
            return "stale"
        if state == "approve":
            return "approve" if reviewed(row, dec) else "stale"
        if state in ("reject", "skip", "recut_suggested", "pending"):
            return state
        return "pending"

    # ------------------------------------------------------------------
    # Filtering & listing
    # ------------------------------------------------------------------
    def available_tags(self) -> List[str]:
        tags = list(STANDARD_TAG_FILTERS)
        for row in self._queue:
            for tag in row_tags(row):
                if tag not in tags:
                    tags.append(tag)
        return tags

    def available_sources(self) -> List[str]:
        return ["all"] + sorted({str(r.get("source", "")) for r in self._queue if r.get("source")})

    def set_filters(
        self,
        *,
        tag: Optional[str] = None,
        warning_category: Optional[str] = None,
        status: Optional[str] = None,
        source: Optional[str] = None,
        search: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if tag is not None:
            self.filters["tag"] = tag
        if warning_category is not None:
            self.filters["warning_category"] = warning_category
        if status is not None:
            self.filters["status"] = status
        if source is not None:
            self.filters["source"] = source
        if search is not None:
            self.filters["search"] = search
        rows = self.filter_rows(**self.filters)
        names = [r["file_name"] for r in rows]
        if self.current_file_name not in names:
            self.current_file_name = names[0] if names else None
        self._save_session()
        return rows

    def filter_rows(
        self,
        tag: str = "all",
        warning_category: str = "all",
        status: str = "pending",
        source: str = "all",
        search: str = "",
        tags: Optional[Iterable[str]] = None,
        match_all_tags: bool = False,
    ) -> List[Dict[str, Any]]:
        """Filter queue rows by tag(s), warning category, review status, source, and text."""
        required_tags: List[str] = []
        if tag and tag != "all":
            required_tags.append(tag)
        if tags is not None:
            for t in tags:
                if t and t != "all" and t not in required_tags:
                    required_tags.append(t)

        needle = (search or "").strip().casefold()
        matched: List[Dict[str, Any]] = []

        for row in self._queue:
            r_status = self.row_status(row)
            if status == "pending":
                if r_status not in ("pending", "stale"):
                    continue
            elif status == "unapproved":
                if r_status == "approve":
                    continue
            elif status != "all":
                if r_status != status:
                    continue

            if source and source != "all" and row.get("source") != source:
                continue

            if required_tags:
                r_tags = set(row_tags(row))
                if match_all_tags:
                    if not all(t in r_tags for t in required_tags):
                        continue
                else:
                    if not any(t in r_tags for t in required_tags):
                        continue

            if warning_category and warning_category != "all":
                w = categorize_warnings(row)
                if warning_category == "any_warning":
                    if not w["all_warnings"]:
                        continue
                elif warning_category in ("noise", "clipping", "mic", "speaker", "hard_errors"):
                    if not w[warning_category]:
                        continue
                else:
                    raise ValueError(f"Unknown warning category: {warning_category}")

            if needle:
                dec = self._decisions.get(row["file_name"], {})
                haystack = " ".join(
                    str(v)
                    for v in (
                        row.get("file_name", ""),
                        row.get("source", ""),
                        row.get("text", ""),
                        row.get("display_text", ""),
                        dec.get("corrected_text", ""),
                        dec.get("note", ""),
                    )
                ).casefold()
                if needle not in haystack:
                    continue

            matched.append(row)

        matched.sort(
            key=lambda r: (
                "speaker_outlier_investigate" not in row_tags(r)
                and "speaker_uncertain" not in row_tags(r),
                not bool(r.get("hard_errors")),
                str(r.get("source", "")),
                float(r.get("start", 0.0)),
                str(r.get("file_name", "")),
            )
        )
        return matched

    # ------------------------------------------------------------------
    # Clip inspection, source context extraction, and progress summary
    # ------------------------------------------------------------------
    def extract_context_audio(
        self,
        row: Dict[str, Any],
        context_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Extract before/after source context window without loading whole source."""
        pad = self.context_sec if context_sec is None else max(0.0, float(context_sec))
        source_name = row.get("source", "")
        recordings = self.get_recordings()
        source_path = recordings.get(source_name)
        clip_start = float(row.get("original_start", row.get("start", 0.0)))
        clip_end = float(row.get("original_end", row.get("end", clip_start)))

        if source_path is None or not Path(source_path).is_file():
            return {
                "available": False,
                "path": None,
                "source": source_name,
                "context_start": max(0.0, clip_start - pad),
                "context_end": clip_end + pad,
                "clip_start": clip_start,
                "clip_end": clip_end,
                "error": f"Source file not found for context playback: {source_name}",
            }

        source_path = Path(source_path)
        self.context_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.context_dir / f"{Path(row['file_name']).stem}_ctx_{pad:.1f}s.wav"

        try:
            sf_error: Optional[Exception] = None
            if sf is not None:
                try:
                    info = sf.info(str(source_path))
                    c_start = max(0.0, clip_start - pad)
                    c_end = min(float(info.duration), clip_end + pad)
                    with sf.SoundFile(str(source_path)) as handle:
                        handle.seek(round(c_start * info.samplerate))
                        wav = handle.read(
                            max(1, round((c_end - c_start) * info.samplerate)),
                            dtype="float32",
                            always_2d=True,
                        ).mean(axis=1)
                    _write_wav_pcm16(out_path, wav, info.samplerate)
                    return {
                        "available": True,
                        "path": str(out_path),
                        "source": source_name,
                        "context_start": c_start,
                        "context_end": c_end,
                        "clip_start": clip_start,
                        "clip_end": clip_end,
                        "samplerate": int(info.samplerate),
                        "duration": max(0.0, c_end - c_start),
                        "reader": "soundfile",
                        "error": None,
                    }
                except Exception as exc:
                    # AAC-in-MP3 or unsupported libsndfile formats fall through cleanly to wave/ffmpeg.
                    sf_error = exc

            if source_path.suffix.lower() == ".wav":
                try:
                    c_start = max(0.0, clip_start - pad)
                    with wave.open(str(source_path), "rb") as wf:
                        total_dur = wf.getnframes() / float(wf.getframerate())
                    c_end = min(total_dur, clip_end + pad)
                    mono, sr, _ = _read_wav_stdlib(source_path, c_start, c_end)
                    _write_wav_pcm16(out_path, mono, sr)
                    return {
                        "available": True,
                        "path": str(out_path),
                        "source": source_name,
                        "context_start": c_start,
                        "context_end": c_end,
                        "clip_start": clip_start,
                        "clip_end": clip_end,
                        "samplerate": sr,
                        "duration": max(0.0, c_end - c_start),
                        "reader": "wave",
                        "error": None,
                    }
                except Exception:
                    pass

            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg:
                c_start = max(0.0, clip_start - pad)
                c_end = clip_end + pad
                dur = max(0.1, c_end - c_start)
                subprocess.run(
                    [
                        ffmpeg,
                        "-nostdin",
                        "-v",
                        "error",
                        "-y",
                        "-ss",
                        f"{c_start:.3f}",
                        "-t",
                        f"{dur:.3f}",
                        "-i",
                        str(source_path),
                        "-ac",
                        "1",
                        "-ar",
                        "24000",
                        "-c:a",
                        "pcm_s16le",
                        str(out_path),
                    ],
                    check=True,
                )
                return {
                    "available": True,
                    "path": str(out_path),
                    "source": source_name,
                    "context_start": c_start,
                    "context_end": c_end,
                    "clip_start": clip_start,
                    "clip_end": clip_end,
                    "samplerate": 24000,
                    "duration": dur,
                    "reader": "ffmpeg",
                    "error": None,
                }

            detail = f" (soundfile error: {sf_error})" if sf_error is not None else ""
            return {
                "available": False,
                "path": None,
                "source": source_name,
                "context_start": max(0.0, clip_start - pad),
                "context_end": clip_end + pad,
                "clip_start": clip_start,
                "clip_end": clip_end,
                "error": f"Neither soundfile/wave nor ffmpeg could decode source {source_name}{detail}.",
            }
        except Exception as exc:
            return {
                "available": False,
                "path": None,
                "source": source_name,
                "context_start": max(0.0, clip_start - pad),
                "context_end": clip_end + pad,
                "clip_start": clip_start,
                "clip_end": clip_end,
                "error": f"Failed to extract source context: {exc}",
            }

    def inspect_clip(
        self,
        file_name: str,
        include_context: bool = True,
        include_plot: bool = True,
        context_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Load full review view model for a single clip."""
        row = self.get_row(file_name)
        dec = self.get_decision(file_name)
        status = self.row_status(row)

        clip_path: Optional[Path] = None
        clip_audio_error: Optional[str] = None
        wav: Any = None
        sr: Optional[int] = None
        try:
            clip_path = self.resolve_clip_audio_path(row)
            if clip_path.is_file():
                wav, sr = read_audio_mono(clip_path)
            else:
                clip_audio_error = f"Clip audio file missing: {clip_path}"
        except Exception as exc:
            clip_audio_error = str(exc)

        effective_text = dec.get("corrected_text") or row.get("display_text") or row.get("text", "")
        text_preview = text_pipeline_preview(effective_text, row=row)
        warnings = categorize_warnings(row)
        plot_data = compute_pitch_volume_data(row, wav=wav, sr=sr) if include_plot else None
        context = self.extract_context_audio(row, context_sec=context_sec) if include_context else None

        orig_start = float(row.get("original_start", row.get("start", 0.0)))
        orig_end = float(row.get("original_end", row.get("end", orig_start)))
        return {
            "file_name": file_name,
            "source": row.get("source", ""),
            "start": float(row.get("start", 0.0)),
            "end": float(row.get("end", 0.0)),
            "original_start": orig_start,
            "original_end": orig_end,
            "timestamp_range": f"{format_timestamp(orig_start)} – {format_timestamp(orig_end)}",
            "duration": float(row.get("duration", max(0.0, orig_end - orig_start))),
            "clip_audio_path": str(clip_path) if clip_path is not None else None,
            "clip_audio_error": clip_audio_error,
            "context_audio": context,
            "text": effective_text,
            "original_text": row.get("text", ""),
            "text_preview": text_preview,
            "tags": row_tags(row),
            "warnings": warnings,
            "speaker_similarity": row.get("speaker_similarity"),
            "speaker_cluster_id": row.get("speaker_cluster_id"),
            "duplicate_group_id": row.get("duplicate_group_id"),
            "scene_group": row.get("scene_group"),
            "quality": row.get("quality") or {},
            "diagnostics": row.get("diagnostics") or {},
            "status": status,
            "fingerprint": fingerprint(row),
            "decision": dec,
            "plot_data": plot_data,
            "frozen": self.is_frozen,
        }

    def progress_summary(self) -> Dict[str, Any]:
        """Compute exact review progress counts across the queue."""
        counts = {
            "total": len(self._queue),
            "approve": 0,
            "reject": 0,
            "skip": 0,
            "recut_suggested": 0,
            "superseded": 0,
            "stale": 0,
            "pending": 0,
        }
        by_source: Dict[str, Dict[str, int]] = {}
        by_tag: Dict[str, int] = {}

        for row in self._queue:
            st = self.row_status(row)
            counts[st] = counts.get(st, 0) + 1
            src = str(row.get("source", "unknown"))
            src_counts = by_source.setdefault(src, {"total": 0, "approve": 0, "reject": 0, "pending": 0})
            src_counts["total"] += 1
            if st in ("approve", "reject"):
                src_counts[st] += 1
            elif st in ("pending", "stale"):
                src_counts["pending"] += 1
            for tag in row_tags(row):
                by_tag[tag] = by_tag.get(tag, 0) + 1

        decided = counts["approve"] + counts["reject"] + counts["superseded"]
        counts["decided"] = decided
        counts["reviewed_percent"] = round(100.0 * decided / counts["total"], 1) if counts["total"] else 0.0
        counts["by_source"] = by_source
        counts["by_tag"] = by_tag
        counts["frozen"] = self.is_frozen
        return counts

    # ------------------------------------------------------------------
    # Review actions (immediate atomic persistence to decisions.json)
    # ------------------------------------------------------------------
    def _ensure_mutable(self) -> None:
        if self.is_frozen:
            raise ValueError(
                "Dataset release is frozen (release.json exists). Create a new dataset version before editing reviews."
            )

    def _advance_cursor(self, completed_file_name: str) -> Optional[str]:
        rows = self.filter_rows(**self.filters)
        names = [r["file_name"] for r in rows]
        if not names:
            self.current_file_name = None
        elif completed_file_name in names:
            idx = names.index(completed_file_name)
            self.current_file_name = names[(idx + 1) % len(names)]
        else:
            self.current_file_name = names[0]
        self._save_session()
        return self.current_file_name

    def approve(
        self,
        file_name: str,
        *,
        text: str,
        transcript_ok: bool,
        speaker_ok: bool,
        audio_ok: bool,
        boundary_ok: bool,
        reviewer: str,
        note: str,
        confirmed_tags: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Approve ONE clip after verifying all mandatory human review gates."""
        self._ensure_mutable()
        row = self.get_row(file_name)
        reviewer_clean = (reviewer or "").strip()
        note_clean = (note or "").strip()
        text_clean = (text or "").strip()

        if not reviewer_clean or not note_clean:
            raise ValueError("Reviewer name and listening/investigation note are required.")
        if not text_clean:
            raise ValueError("Exact transcript is required for approval.")
        if row.get("hard_errors"):
            raise ValueError(
                f"Cannot approve clip with hard errors: {', '.join(map(str, row['hard_errors']))}"
            )
        if not all(flag is True for flag in (transcript_ok, speaker_ok, audio_ok, boundary_ok)):
            raise ValueError(
                "Approval requires all four explicit checks: transcript_ok, speaker_ok, audio_ok, boundary_ok."
            )

        clip_path = self.resolve_clip_audio_path(row)
        if not clip_path.is_file():
            raise ValueError(f"Clip audio file does not exist: {clip_path}")
        if digest(clip_path) != row.get("audio_sha256"):
            raise ValueError("Audio SHA-256 changed since audit. Re-audit before approving.")

        entry: Dict[str, Any] = {
            "fingerprint": fingerprint(row),
            "corrected_text": text_clean,
            "decision": "approve",
            "transcript_ok": True,
            "speaker_ok": True,
            "audio_ok": True,
            "boundary_ok": True,
            "human_clip_review": True,
            "review_ui": "colab_native",
            "reviewer": reviewer_clean,
            "note": note_clean,
            "reviewed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if confirmed_tags is not None:
            entry["confirmed_tags"] = [str(t).strip() for t in confirmed_tags if str(t).strip()]

        if not reviewed(row, entry):
            raise ValueError("Approval entry failed common.reviewed() contract check.")

        with _LOCK:
            self._decisions[file_name] = entry
            write_json(self.decisions_path, self._decisions)
            self.reviewer = reviewer_clean
            self._advance_cursor(file_name)
        return entry

    def reject(
        self,
        file_name: str,
        *,
        reviewer: str,
        note: str,
        text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Reject ONE clip and persist immediately to decisions.json."""
        self._ensure_mutable()
        row = self.get_row(file_name)
        reviewer_clean = (reviewer or "").strip()
        note_clean = (note or "").strip()
        if not reviewer_clean or not note_clean:
            raise ValueError("Reviewer name and rejection reason note are required.")

        text_clean = (row.get("text", "") if text is None else text).strip()
        entry: Dict[str, Any] = {
            "fingerprint": fingerprint(row),
            "corrected_text": text_clean,
            "decision": "reject",
            "transcript_ok": False,
            "speaker_ok": False,
            "audio_ok": False,
            "boundary_ok": False,
            "human_clip_review": True,
            "review_ui": "colab_native",
            "reviewer": reviewer_clean,
            "note": note_clean,
            "reviewed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with _LOCK:
            self._decisions[file_name] = entry
            write_json(self.decisions_path, self._decisions)
            self.reviewer = reviewer_clean
            self._advance_cursor(file_name)
        return entry

    def skip(
        self,
        file_name: str,
        *,
        reviewer: str = "",
        note: str = "",
    ) -> Dict[str, Any]:
        """Skip ONE clip for later inspection (NEVER counts as approved)."""
        self._ensure_mutable()
        row = self.get_row(file_name)
        reviewer_clean = (reviewer or self.reviewer or "").strip()
        entry: Dict[str, Any] = {
            "fingerprint": fingerprint(row),
            "corrected_text": self.get_decision(file_name).get("corrected_text", row.get("text", "")).strip(),
            "decision": "skip",
            "transcript_ok": False,
            "speaker_ok": False,
            "audio_ok": False,
            "boundary_ok": False,
            "human_clip_review": False,
            "review_ui": "colab_native",
            "reviewer": reviewer_clean,
            "note": (note or "").strip(),
            "reviewed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with _LOCK:
            self._decisions[file_name] = entry
            write_json(self.decisions_path, self._decisions)
            if reviewer_clean:
                self.reviewer = reviewer_clean
            self._advance_cursor(file_name)
        return entry

    def suggest_recut(
        self,
        file_name: str,
        *,
        new_start: float,
        new_end: float,
        text: str,
        reviewer: str,
        note: str,
        execute: bool = False,
    ) -> Dict[str, Any]:
        """Record a recut boundary suggestion (or execute recut into a pending new clip).

        Neither mode ever auto-approves the clip or its replacement.
        """
        self._ensure_mutable()
        row = self.get_row(file_name)
        start_val = float(new_start)
        end_val = float(new_end)
        text_clean = (text or "").strip()
        reviewer_clean = (reviewer or "").strip()
        note_clean = (note or "").strip()

        if not (math.isfinite(start_val) and math.isfinite(end_val)):
            raise ValueError("Recut start and end must be finite numbers.")
        if start_val < 0.0 or end_val <= start_val:
            raise ValueError("Recut interval must satisfy 0 <= new_start < new_end.")
        if not (1.0 <= (end_val - start_val) <= 20.0):
            raise ValueError("Recut duration must be between 1 and 20 seconds.")
        if not text_clean or not reviewer_clean or not note_clean:
            raise ValueError("Proposed transcript, reviewer name, and recut note are required.")

        if execute:
            import common as common_mod
            import recut as recut_mod

            orig_recut_data = getattr(recut_mod, "DATA", None)
            orig_common_data = getattr(common_mod, "DATA", None)
            try:
                recut_mod.DATA = self.data_dir
                common_mod.DATA = self.data_dir
                new_clip = recut_mod.recut(
                    row["source"], start_val, end_val, text_clean, file_name, note_clean
                )
            finally:
                if orig_recut_data is not None:
                    recut_mod.DATA = orig_recut_data
                if orig_common_data is not None:
                    common_mod.DATA = orig_common_data
            self.reload(restore_session=False)
            self.reviewer = reviewer_clean
            self.current_file_name = new_clip
            self._save_session()
            return {
                "decision": "superseded",
                "replacement": new_clip,
                "human_clip_review": False,
                "note": note_clean,
            }

        entry: Dict[str, Any] = {
            "fingerprint": fingerprint(row),
            "corrected_text": text_clean,
            "decision": "recut_suggested",
            "transcript_ok": False,
            "speaker_ok": False,
            "audio_ok": False,
            "boundary_ok": False,
            "human_clip_review": False,
            "review_ui": "colab_native",
            "reviewer": reviewer_clean,
            "note": note_clean,
            "recut_suggestion": {
                "source": row.get("source", ""),
                "original_start": float(row.get("original_start", row.get("start", 0.0))),
                "original_end": float(row.get("original_end", row.get("end", 0.0))),
                "suggested_start": start_val,
                "suggested_end": end_val,
                "proposed_text": text_clean,
                "note": note_clean,
            },
            "reviewed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with _LOCK:
            self._decisions[file_name] = entry
            write_json(self.decisions_path, self._decisions)
            self.reviewer = reviewer_clean
            self._advance_cursor(file_name)
        return entry


def _warnings_html(warnings: Dict[str, Any]) -> str:
    """Format categorized warnings and suggested tags into concise HTML."""
    sections = [
        ("Lỗi cứng (chặn duyệt)", warnings.get("hard_errors") or [], "#b91c1c", "#fee2e2"),
        ("Cảnh báo nhiễu / nhạc / im lặng", warnings.get("noise") or [], "#92400e", "#fef3c7"),
        ("Cảnh báo clipping / mép cắt", warnings.get("clipping") or [], "#9a3412", "#ffedd5"),
        ("Cảnh báo mic / phổ / âm lượng", warnings.get("mic") or [], "#1e40af", "#dbeafe"),
        ("Cảnh báo người nói / speaker", warnings.get("speaker") or [], "#6b21a8", "#f3e8ff"),
    ]
    blocks: List[str] = []
    for label, items, fg, bg in sections:
        if items:
            badges = " ".join(
                f'<span style="display:inline-block;padding:2px 6px;margin:2px;border-radius:4px;'
                f'background:{bg};color:{fg};font-size:12px;">{html.escape(str(x))}</span>'
                for x in items
            )
            blocks.append(f"<div><b>{html.escape(label)}:</b> {badges}</div>")

    suggested = warnings.get("suggested_tags") or []
    if suggested:
        s_badges = " ".join(
            f'<span style="display:inline-block;padding:2px 6px;margin:2px;border-radius:4px;'
            f'background:#e5e7eb;color:#1f2937;font-size:12px;">{html.escape(str(x))}</span>'
            for x in suggested
        )
        blocks.append(
            f"<div><b>Nhãn gợi ý tự động (chưa xác nhận — cần người nghe kiểm tra):</b> {s_badges}</div>"
        )
    if not blocks:
        return '<div style="color:#166534;">Không có cảnh báo tự động — vẫn cần nghe xác nhận cả 4 mục.</div>'
    return "".join(blocks)


def build_review_widget(controller: Optional[ColabReviewController] = None, **kwargs: Any) -> Any:
    """Build an interactive notebook-native ipywidgets UI (NO Gradio / NO public tunnel)."""
    try:
        import ipywidgets as widgets
        from IPython.display import Audio, clear_output, display
    except ImportError as exc:
        raise ImportError(
            "ipywidgets and IPython are required to render the interactive Colab UI. "
            "Use ColabReviewController directly for headless inspection or tests."
        ) from exc

    ctrl = controller if controller is not None else ColabReviewController(**kwargs)

    progress_html = widgets.HTML()
    tag_dd = widgets.Dropdown(options=ctrl.available_tags(), value=ctrl.filters["tag"], description="Nhãn:")
    warn_dd = widgets.Dropdown(
        options=[
            ("Tất cả", "all"),
            ("Có bất kỳ cảnh báo", "any_warning"),
            ("Nhiễu / nhạc / vang", "noise"),
            ("Clipping / mép cắt", "clipping"),
            ("Mic / phổ / âm lượng", "mic"),
            ("Speaker / người nói", "speaker"),
            ("Lỗi cứng", "hard_errors"),
        ],
        value=ctrl.filters["warning_category"],
        description="Cảnh báo:",
    )
    status_dd = widgets.Dropdown(
        options=[
            ("Chờ duyệt (pending + stale)", "pending"),
            ("Tất cả", "all"),
            ("Đã chấp nhận (approve)", "approve"),
            ("Đã loại (reject)", "reject"),
            ("Đã bỏ qua (skip)", "skip"),
            ("Gợi ý cắt lại (recut)", "recut_suggested"),
            ("Đã thay thế (superseded)", "superseded"),
            ("Hết hạn fingerprint (stale)", "stale"),
        ],
        value=ctrl.filters["status"],
        description="Trạng thái:",
    )
    source_dd = widgets.Dropdown(options=ctrl.available_sources(), value=ctrl.filters["source"], description="Nguồn:")
    search_tb = widgets.Text(value=ctrl.filters["search"], description="Tìm:", placeholder="Từ khóa / tên clip...")
    ctx_slider = widgets.FloatSlider(value=ctrl.context_sec, min=1.0, max=10.0, step=0.5, description="Ngữ cảnh ±s:")

    clip_dd = widgets.Dropdown(options=[], description="Clip:", layout=widgets.Layout(width="68%"))
    prev_btn = widgets.Button(description="◀ Trước", layout=widgets.Layout(width="10%"))
    next_btn = widgets.Button(description="Tiếp ▶", layout=widgets.Layout(width="10%"))
    reload_btn = widgets.Button(description="↻ Tải lại", layout=widgets.Layout(width="10%"))

    meta_html = widgets.HTML()
    warnings_html = widgets.HTML()
    clip_audio_out = widgets.Output()
    context_audio_out = widgets.Output()
    plot_out = widgets.Output()

    transcript_ta = widgets.Textarea(description="Transcript:", layout=widgets.Layout(width="98%", height="85px"))
    preview_btn = widgets.Button(description="Xem trước display/spoken/phonemes", layout=widgets.Layout(width="260px"))
    preview_html = widgets.HTML()

    chk_transcript = widgets.Checkbox(value=False, description="1. Đúng transcript + dấu câu")
    chk_speaker = widgets.Checkbox(value=False, description="2. Đúng người nói mục tiêu")
    chk_audio = widgets.Checkbox(value=False, description="3. Audio sạch (không nhạc át / clipping)")
    chk_boundary = widgets.Checkbox(value=False, description="4. Ranh giới câu / ý tự nhiên")

    reviewer_tb = widgets.Text(value=ctrl.reviewer, description="Người duyệt:", placeholder="Tên người nghe duyệt")
    note_ta = widgets.Textarea(description="Ghi chú:", placeholder="Ghi chú kiểm nghe / lý do duyệt hoặc loại...", layout=widgets.Layout(width="98%", height="60px"))

    approve_btn = widgets.Button(description="✓ Chấp nhận (1 clip)", button_style="success")
    reject_btn = widgets.Button(description="✗ Loại (Reject)", button_style="danger")
    skip_btn = widgets.Button(description="↷ Bỏ qua (Skip)", button_style="warning")

    recut_start_ft = widgets.FloatText(description="Start mới (s):")
    recut_end_ft = widgets.FloatText(description="End mới (s):")
    recut_suggest_btn = widgets.Button(description="Lưu gợi ý cắt lại", button_style="info")
    recut_exec_btn = widgets.Button(description="Tạo clip cắt lại (chờ duyệt mới)")
    recut_box = widgets.Accordion(
        children=[
            widgets.VBox([
                widgets.HBox([recut_start_ft, recut_end_ft]),
                widgets.HBox([recut_suggest_btn, recut_exec_btn]),
            ])
        ]
    )
    recut_box.set_title(0, "Đề xuất / Cắt lại ranh giới (1–20 giây, không tự duyệt)")
    recut_box.selected_index = None

    feedback_html = widgets.HTML()
    _state = {"updating": False}

    def _render_progress() -> None:
        p = ctrl.progress_summary()
        frozen_badge = ' <b style="color:#b91c1c;">[RELEASE ĐÃ KHÓA — CHỈ XEM]</b>' if p["frozen"] else ""
        progress_html.value = (
            f'<div style="padding:8px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px;">'
            f'<b>Tiến độ duyệt thủ công (KHÔNG tự duyệt hàng loạt):</b> '
            f'Tổng {p["total"]} | Chấp nhận: <b style="color:#15803d">{p["approve"]}</b> | '
            f'Loại: <b style="color:#b91c1c">{p["reject"]}</b> | '
            f'Bỏ qua: <b>{p["skip"]}</b> | Gợi ý cắt lại: <b>{p["recut_suggested"]}</b> | '
            f'Chờ duyệt: <b>{p["pending"]}</b> | Stale: <b>{p["stale"]}</b> '
            f'({p["reviewed_percent"]:.1f}%){frozen_badge}</div>'
        )

    def _render_preview(text_value: str, row: Optional[Dict[str, Any]] = None) -> None:
        prev = text_pipeline_preview(text_value, row=row)
        phones_disp = html.escape(prev["phonemes"]) if prev["phonemes"] else "<i>(chưa có — kiểm tra sea-g2p)</i>"
        unapproved = prev.get("unapproved_matches") or []
        unapproved_disp = (
            f'<div style="color:#92400e;font-size:11px;"><b>Tên riêng chưa chốt cách đọc:</b> '
            f'{html.escape(", ".join(str(x) for x in unapproved))}</div>'
            if unapproved
            else ""
        )
        notes_disp = (
            f'<div style="color:#6b7280;font-size:11px;">{html.escape("; ".join(prev["notes"]))}</div>'
            if prev["notes"]
            else ""
        )
        preview_html.value = (
            '<div style="padding:6px 8px;background:#f9fafb;border:1px solid #e5e7eb;border-radius:4px;font-size:12px;">'
            f'<div><b>display_text:</b> {html.escape(prev["display_text"])}</div>'
            f'<div><b>spoken_text:</b> {html.escape(prev["spoken_text"])}</div>'
            f'<div><b>normalized_text:</b> {html.escape(prev["normalized_text"])}</div>'
            f'<div><b>phonemes:</b> <code>{phones_disp}</code></div>'
            f"{unapproved_disp}{notes_disp}</div>"
        )

    def _load_selected_clip(file_name: Optional[str]) -> None:
        _render_progress()
        if not file_name:
            meta_html.value = "<i>Không có clip nào khớp bộ lọc hiện tại.</i>"
            warnings_html.value = ""
            preview_html.value = ""
            transcript_ta.value = ""
            with clip_audio_out:
                clear_output()
            with context_audio_out:
                clear_output()
            with plot_out:
                clear_output()
            return

        ctrl.current_file_name = file_name
        ctrl.context_sec = float(ctx_slider.value)
        info = ctrl.inspect_clip(file_name, include_context=True, include_plot=True, context_sec=ctrl.context_sec)
        dec = info["decision"]

        sim_txt = f"{info['speaker_similarity']:.3f}" if isinstance(info["speaker_similarity"], (int, float)) else "N/A"
        cluster_txt = str(info["speaker_cluster_id"]) if info.get("speaker_cluster_id") is not None else "N/A"
        meta_html.value = (
            '<div style="padding:6px 8px;background:#eff6ff;border:1px solid #bfdbfe;border-radius:4px;font-size:13px;">'
            f'<b>Clip:</b> <code>{html.escape(file_name)}</code> | '
            f'<b>Trạng thái:</b> <code>{html.escape(info["status"])}</code><br/>'
            f'<b>Nguồn:</b> <code>{html.escape(info["source"])}</code> | '
            f'<b>Mốc gốc:</b> {info["original_start"]:.2f}s – {info["original_end"]:.2f}s '
            f'({html.escape(info["timestamp_range"])}) | '
            f'<b>Thời lượng:</b> {info["duration"]:.2f}s<br/>'
            f'<b>Speaker similarity:</b> {sim_txt} | <b>Cluster:</b> {html.escape(cluster_txt)} | '
            f'<b>Fingerprint:</b> <code>{info["fingerprint"][:12]}...</code></div>'
        )
        warnings_html.value = _warnings_html(info["warnings"])

        transcript_ta.value = info["text"]
        _render_preview(info["text"], row=ctrl.get_row(file_name))
        chk_transcript.value = bool(dec.get("transcript_ok", False))
        chk_speaker.value = bool(dec.get("speaker_ok", False))
        chk_audio.value = bool(dec.get("audio_ok", False))
        chk_boundary.value = bool(dec.get("boundary_ok", False))
        if dec.get("reviewer") and not reviewer_tb.value:
            reviewer_tb.value = str(dec["reviewer"])
        note_ta.value = str(dec.get("note", ""))
        recut_start_ft.value = round(info["original_start"], 2)
        recut_end_ft.value = round(info["original_end"], 2)

        with clip_audio_out:
            clear_output(wait=True)
            if info["clip_audio_path"] and Path(info["clip_audio_path"]).is_file():
                display(widgets.HTML("<b>Audio clip:</b>"))
                display(Audio(filename=info["clip_audio_path"], autoplay=False))
            else:
                display(widgets.HTML(f'<span style="color:#b91c1c;">{html.escape(str(info["clip_audio_error"]))}</span>'))

        with context_audio_out:
            clear_output(wait=True)
            ctx = info.get("context_audio") or {}
            if ctx.get("available") and ctx.get("path"):
                display(
                    widgets.HTML(
                        f"<b>Ngữ cảnh nguồn (±{ctrl.context_sec:.1f}s: "
                        f"{ctx['context_start']:.2f}s – {ctx['context_end']:.2f}s):</b>"
                    )
                )
                display(Audio(filename=ctx["path"], autoplay=False))
            else:
                display(widgets.HTML(f'<span style="color:#6b7280;">{html.escape(str(ctx.get("error", "Không có ngữ cảnh")))}</span>'))

        with plot_out:
            clear_output(wait=True)
            plot_data = info.get("plot_data")
            if plot_data is not None:
                png = render_pitch_volume_plot(plot_data, title=f"{file_name} ({info['source']})")
                if png is not None:
                    display(widgets.Image(value=png, format="png"))
                else:
                    display(widgets.HTML(render_pitch_volume_svg(plot_data, title=file_name)))

    def _refresh_list(_change: Any = None) -> None:
        if _state["updating"]:
            return
        _state["updating"] = True
        try:
            rows = ctrl.set_filters(
                tag=tag_dd.value,
                warning_category=warn_dd.value,
                status=status_dd.value,
                source=source_dd.value,
                search=search_tb.value,
            )
            options = [
                (
                    f"{r['file_name']} | {float(r.get('duration', 0)):.2f}s | {ctrl.row_status(r)}",
                    r["file_name"],
                )
                for r in rows[:300]
            ]
            clip_dd.options = options
            if options:
                target = ctrl.current_file_name if any(v == ctrl.current_file_name for _, v in options) else options[0][1]
                clip_dd.value = target
                _load_selected_clip(target)
            else:
                clip_dd.value = None
                _load_selected_clip(None)
        finally:
            _state["updating"] = False

    def _on_clip_change(change: Dict[str, Any]) -> None:
        if _state["updating"]:
            return
        _load_selected_clip(change.get("new"))

    def _step(delta: int) -> None:
        vals = [v for _, v in clip_dd.options]
        if not vals or clip_dd.value not in vals:
            return
        idx = (vals.index(clip_dd.value) + delta) % len(vals)
        clip_dd.value = vals[idx]

    def _set_feedback(msg: str, ok: bool = True) -> None:
        color = "#15803d" if ok else "#b91c1c"
        feedback_html.value = f'<div style="color:{color};font-weight:600;padding:4px 0;">{html.escape(msg)}</div>'

    def _on_approve(_btn: Any) -> None:
        try:
            name = clip_dd.value
            if not name:
                raise ValueError("Chưa chọn clip.")
            ctrl.approve(
                name,
                text=transcript_ta.value,
                transcript_ok=bool(chk_transcript.value),
                speaker_ok=bool(chk_speaker.value),
                audio_ok=bool(chk_audio.value),
                boundary_ok=bool(chk_boundary.value),
                reviewer=reviewer_tb.value,
                note=note_ta.value,
            )
            _set_feedback(f"Đã lưu CHẤP NHẬN: {name} -> decisions.json", ok=True)
            _refresh_list()
        except Exception as exc:
            _set_feedback(f"Không thể chấp nhận: {exc}", ok=False)

    def _on_reject(_btn: Any) -> None:
        try:
            name = clip_dd.value
            if not name:
                raise ValueError("Chưa chọn clip.")
            ctrl.reject(name, reviewer=reviewer_tb.value, note=note_ta.value, text=transcript_ta.value)
            _set_feedback(f"Đã lưu LOẠI (reject): {name} -> decisions.json", ok=True)
            _refresh_list()
        except Exception as exc:
            _set_feedback(f"Không thể loại clip: {exc}", ok=False)

    def _on_skip(_btn: Any) -> None:
        try:
            name = clip_dd.value
            if not name:
                raise ValueError("Chưa chọn clip.")
            ctrl.skip(name, reviewer=reviewer_tb.value, note=note_ta.value)
            _set_feedback(f"Đã lưu BỎ QUA (skip): {name} -> decisions.json", ok=True)
            _refresh_list()
        except Exception as exc:
            _set_feedback(f"Không thể bỏ qua clip: {exc}", ok=False)

    def _on_recut(execute: bool) -> None:
        try:
            name = clip_dd.value
            if not name:
                raise ValueError("Chưa chọn clip.")
            res = ctrl.suggest_recut(
                name,
                new_start=recut_start_ft.value,
                new_end=recut_end_ft.value,
                text=transcript_ta.value,
                reviewer=reviewer_tb.value,
                note=note_ta.value,
                execute=execute,
            )
            if execute:
                _set_feedback(
                    f"Đã tạo clip cắt lại {res['replacement']} (chờ nghe duyệt mới; clip cũ đã đánh dấu superseded).",
                    ok=True,
                )
            else:
                _set_feedback(f"Đã lưu gợi ý cắt lại cho {name} -> decisions.json", ok=True)
            _refresh_list()
        except Exception as exc:
            _set_feedback(f"Lỗi cắt lại: {exc}", ok=False)

    for w in (tag_dd, warn_dd, status_dd, source_dd, search_tb):
        w.observe(_refresh_list, names="value")
    ctx_slider.observe(lambda _c: _load_selected_clip(clip_dd.value), names="value")
    clip_dd.observe(_on_clip_change, names="value")
    prev_btn.on_click(lambda _b: _step(-1))
    next_btn.on_click(lambda _b: _step(1))
    reload_btn.on_click(lambda _b: (ctrl.reload(restore_session=False), _refresh_list()))
    preview_btn.on_click(lambda _b: _render_preview(transcript_ta.value, row=ctrl.get_row(clip_dd.value) if clip_dd.value else None))
    approve_btn.on_click(_on_approve)
    reject_btn.on_click(_on_reject)
    skip_btn.on_click(_on_skip)
    recut_suggest_btn.on_click(lambda _b: _on_recut(False))
    recut_exec_btn.on_click(lambda _b: _on_recut(True))

    _refresh_list()

    ui = widgets.VBox(
        [
            widgets.HTML("<h3>VieNeu 4Promax — Duyệt dữ liệu ngay trong Colab (không public link)</h3>"),
            progress_html,
            widgets.HBox([tag_dd, warn_dd, status_dd]),
            widgets.HBox([source_dd, search_tb, ctx_slider]),
            widgets.HBox([clip_dd, prev_btn, next_btn, reload_btn]),
            meta_html,
            warnings_html,
            widgets.HBox([clip_audio_out, context_audio_out]),
            plot_out,
            transcript_ta,
            preview_btn,
            preview_html,
            widgets.VBox([chk_transcript, chk_speaker, chk_audio, chk_boundary]),
            reviewer_tb,
            note_ta,
            widgets.HBox([approve_btn, reject_btn, skip_btn]),
            recut_box,
            feedback_html,
        ]
    )
    return ui


def launch_colab_review(
    data_dir: Optional[Path] = None,
    context_dir: Optional[Path] = None,
    recordings: Optional[Dict[str, Path]] = None,
    display_ui: bool = True,
) -> Tuple[ColabReviewController, Any]:
    """Instantiate controller + ipywidgets UI and optionally display it in notebook."""
    ctrl = ColabReviewController(
        data_dir=data_dir,
        context_dir=context_dir,
        recordings=recordings,
        restore_session=True,
    )
    widget = build_review_widget(ctrl)
    if display_ui:
        from IPython.display import display

        display(widget)
    return ctrl, widget
