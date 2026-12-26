"""Bounded streaming audio I/O, per-clip/per-source quality & microphone diagnostics.

Explicitly separates ``measured`` waveform/spectral quantities from ``estimated``
heuristic indicators (noise floor, speech loudness, reverb, music, overlap).
Never loads multi-hour recordings into RAM and never modifies source audio files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from common import write_json

try:
    import soundfile as _sf
except Exception:  # pragma: no cover - optional in minimal Python envs
    _sf = None


BAND_EDGES_HZ: Tuple[Tuple[str, float, float], ...] = (
    ("sub_bass_0_80", 0.0, 80.0),
    ("bass_80_250", 80.0, 250.0),
    ("low_mid_250_500", 250.0, 500.0),
    ("mid_500_2000", 500.0, 2000.0),
    ("presence_2000_4000", 2000.0, 4000.0),
    ("brilliance_4000_8000", 4000.0, 8000.0),
    ("air_8000_plus", 8000.0, 1e9),
)

ESTIMATED_METRIC_NAMES: Tuple[str, ...] = (
    "noise_floor_db",
    "speech_loudness_db",
    "dynamic_range_db",
    "snr_estimate_db",
    "reverb_indicator",
    "reverb_suspected",
    "background_music_indicator",
    "background_music_suspected",
    "overlap_speech_indicator",
    "overlap_speech_suspected",
    "conservative_gain_db",
)


@dataclass
class AudioChunk:
    """One bounded chunk yielded from a source recording."""

    chunk_index: int
    core_start: float
    core_end: float
    read_start: float
    read_end: float
    samples: np.ndarray
    sample_rate: int


def _db(val: float, floor: float = 1e-12) -> float:
    return float(10.0 * math.log10(max(float(val), floor)))


def _amp_db(val: float, floor: float = 1e-8) -> float:
    return float(20.0 * math.log10(max(float(val), floor)))


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def has_ffprobe() -> bool:
    return shutil.which("ffprobe") is not None


def _decode_pcm_bytes(raw: bytes, sampwidth: int, channels: int) -> np.ndarray:
    if not raw:
        return np.zeros((0, channels), dtype=np.float32)
    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        vals = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        vals = np.where(vals & 0x800000, vals - 0x1000000, vals)
        arr = vals.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")
    usable = (len(arr) // channels) * channels
    return arr[:usable].reshape(-1, channels)


def _read_wave_stdlib(
    path: Path,
    start_frame: int = 0,
    num_frames: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        total = wf.getnframes()
        start_frame = max(0, min(int(start_frame), total))
        wf.setpos(start_frame)
        to_read = total - start_frame if num_frames is None else max(0, min(int(num_frames), total - start_frame))
        raw = wf.readframes(to_read)
    data = _decode_pcm_bytes(raw, sw, ch)
    return data, sr


def write_wav_pcm(path: Path, wav: np.ndarray, sr: int, subtype: str = "PCM_24") -> None:
    """Write mono/multi-channel float32 waveform to PCM WAV cleanly without requiring soundfile."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(wav, dtype=np.float32)
    arr = np.clip(arr, -1.0, 1.0)
    if _sf is not None:
        _sf.write(str(path), arr, int(sr), subtype=subtype)
        return
    if arr.ndim == 1:
        arr_2d = arr[:, None]
    elif arr.ndim == 2:
        arr_2d = arr
    else:
        raise ValueError(f"Expected 1D or 2D audio, got shape {arr.shape}")
    channels = arr_2d.shape[1]
    sampwidth = 3 if subtype == "PCM_24" else 2
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(int(sr))
        flat = arr_2d.reshape(-1)
        if sampwidth == 3:
            scaled = np.clip(np.round(flat * 8388607.0), -8388608, 8388607).astype("<i4")
            raw_i4 = scaled.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
            wf.writeframes(raw_i4)
        else:
            scaled = np.clip(np.round(flat * 32767.0), -32768, 32767).astype("<i2")
            wf.writeframes(scaled.tobytes())


def resample_mono(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D float32 mono waveform using soxr, scipy, or bandlimited FFT numpy fallback."""
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    x = x.reshape(-1)
    orig_sr = int(orig_sr)
    target_sr = int(target_sr)
    if orig_sr == target_sr or len(x) == 0:
        return x.astype(np.float32, copy=False)
    try:
        import soxr  # type: ignore

        return soxr.resample(x, orig_sr, target_sr).astype(np.float32)
    except Exception:
        pass
    try:
        from scipy.signal import resample_poly  # type: ignore

        g = math.gcd(orig_sr, target_sr)
        return resample_poly(x, target_sr // g, orig_sr // g).astype(np.float32)
    except Exception:
        pass
    # Pure-numpy bandlimited FFT resampling for short/chunked segments
    n_in = len(x)
    n_out = max(1, int(round(n_in * target_sr / orig_sr)))
    spec = np.fft.rfft(x.astype(np.float64))
    out_bins = n_out // 2 + 1
    out_spec = np.zeros(out_bins, dtype=np.complex128)
    copy_bins = min(len(spec), out_bins)
    out_spec[:copy_bins] = spec[:copy_bins]
    y = np.fft.irfft(out_spec, n=n_out) * (n_out / float(n_in))
    return y.astype(np.float32)


def probe_audio_info(path: Path) -> Dict[str, object]:
    """Read audio container metadata without decoding the entire file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio source not found: {path}")
    size_bytes = path.stat().st_size
    suffix = path.suffix.lower()

    if suffix in (".wav", ".flac", ".ogg") and _sf is not None:
        try:
            info = _sf.info(str(path))
            return {
                "path": str(path),
                "name": path.name,
                "sample_rate": int(info.samplerate),
                "channels": int(info.channels),
                "frames": int(info.frames),
                "duration_sec": float(info.duration),
                "codec_name": str(info.subtype or info.format),
                "bit_rate": None,
                "file_size_bytes": size_bytes,
                "reader": "soundfile",
            }
        except Exception:
            pass

    if suffix == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                sr = wf.getframerate()
                frames = wf.getnframes()
                return {
                    "path": str(path),
                    "name": path.name,
                    "sample_rate": int(sr),
                    "channels": int(wf.getnchannels()),
                    "frames": int(frames),
                    "duration_sec": float(frames / max(1, sr)),
                    "codec_name": f"pcm_{wf.getsampwidth() * 8}",
                    "bit_rate": None,
                    "file_size_bytes": size_bytes,
                    "reader": "wave",
                }
        except Exception:
            pass

    if has_ffprobe():
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "format=duration,bit_rate,size:stream=codec_name,sample_rate,channels,bit_rate,duration",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(proc.stdout or "{}")
        fmt = parsed.get("format") or {}
        stream = (parsed.get("streams") or [{}])[0]
        sr = int(stream.get("sample_rate") or 0)
        channels = int(stream.get("channels") or 0)
        dur = float(stream.get("duration") or fmt.get("duration") or 0.0)
        return {
            "path": str(path),
            "name": path.name,
            "sample_rate": sr,
            "channels": channels,
            "frames": int(round(dur * sr)) if sr and dur else 0,
            "duration_sec": dur,
            "codec_name": str(stream.get("codec_name") or "unknown"),
            "bit_rate": int(stream.get("bit_rate") or fmt.get("bit_rate") or 0) or None,
            "file_size_bytes": size_bytes,
            "reader": "ffprobe",
        }

    raise RuntimeError(
        f"Cannot inspect {path.name}: neither soundfile/wave nor ffprobe can read this format."
    )


def read_audio_segment(
    path: Path,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    *,
    target_sr: Optional[int] = None,
    mono: bool = True,
) -> Tuple[np.ndarray, int]:
    """Read a bounded time slice from WAV/FLAC/MP3/AAC without loading full audio into RAM."""
    path = Path(path)
    info = probe_audio_info(path)
    reader = info["reader"]
    orig_sr = int(info["sample_rate"])
    dur = float(info["duration_sec"])
    s0 = max(0.0, float(start_sec))
    s1 = dur if end_sec is None else min(dur, float(end_sec))
    if s1 <= s0:
        out_sr = int(target_sr or orig_sr or 24000)
        return np.zeros(0, dtype=np.float32), out_sr

    if reader == "soundfile" and _sf is not None:
        with _sf.SoundFile(str(path)) as f:
            f0 = max(0, min(len(f), round(s0 * orig_sr)))
            f1 = max(f0, min(len(f), round(s1 * orig_sr)))
            f.seek(f0)
            arr = f.read(f1 - f0, dtype="float32", always_2d=True)
        out = arr.mean(axis=1) if mono else arr
        if target_sr and int(target_sr) != orig_sr:
            if mono:
                out = resample_mono(out, orig_sr, int(target_sr))
            else:
                out = np.stack([resample_mono(out[:, c], orig_sr, int(target_sr)) for c in range(out.shape[1])], axis=1)
            return out.astype(np.float32), int(target_sr)
        return out.astype(np.float32), orig_sr

    if reader == "wave":
        f0 = round(s0 * orig_sr)
        f1 = round(s1 * orig_sr)
        arr, sr = _read_wave_stdlib(path, f0, max(0, f1 - f0))
        out = arr.mean(axis=1) if mono else arr
        if target_sr and int(target_sr) != sr:
            if mono:
                out = resample_mono(out, sr, int(target_sr))
            else:
                out = np.stack([resample_mono(out[:, c], sr, int(target_sr)) for c in range(out.shape[1])], axis=1)
            return out.astype(np.float32), int(target_sr)
        return out.astype(np.float32), sr

    if not has_ffmpeg():
        raise RuntimeError(f"ffmpeg is required to decode bounded segment from {path.name}")
    out_sr = int(target_sr or orig_sr or 24000)
    out_ch = 1 if mono else max(1, int(info["channels"] or 1))
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-ss",
        f"{s0:.6f}",
        "-i",
        str(path),
        "-t",
        f"{s1 - s0:.6f}",
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        str(out_ch),
        "-ar",
        str(out_sr),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    arr = np.frombuffer(proc.stdout, dtype="<f4").copy()
    if out_ch > 1:
        usable = (len(arr) // out_ch) * out_ch
        arr = arr[:usable].reshape(-1, out_ch)
    return arr.astype(np.float32), out_sr


def stream_source_chunks(
    path: Path,
    *,
    chunk_sec: float = 90.0,
    overlap_sec: float = 15.0,
    target_sr: int = 24000,
    start_at_sec: float = 0.0,
    max_duration_sec: Optional[float] = None,
) -> Iterator[AudioChunk]:
    """Stream mono float32 chunks with symmetric context overlap using bounded RAM.

    Supports WAV/FLAC via direct seek (soundfile/wave) and MP3/AAC/M4A via a
    single sequential ffmpeg float32 pipe (no whole-file decode into RAM).
    """
    if chunk_sec <= 0:
        raise ValueError("chunk_sec must be positive")
    if overlap_sec < 0:
        raise ValueError("overlap_sec cannot be negative")
    path = Path(path)
    info = probe_audio_info(path)
    total_dur = float(info["duration_sec"])
    if max_duration_sec is not None:
        total_dur = min(total_dur, float(start_at_sec) + float(max_duration_sec))
    if total_dur <= start_at_sec:
        return

    reader = info["reader"]
    target_sr = int(target_sr)
    start_at_sec = max(0.0, float(start_at_sec))

    # Direct random-access readers (soundfile / stdlib wave)
    if reader in ("soundfile", "wave"):
        idx = int(math.floor(start_at_sec / chunk_sec))
        core_start = start_at_sec
        while core_start < total_dur - 1e-6:
            core_end = min(total_dur, core_start + chunk_sec)
            read_start = max(0.0, core_start - overlap_sec)
            read_end = min(total_dur, core_end + overlap_sec)
            samples, sr = read_audio_segment(
                path, read_start, read_end, target_sr=target_sr, mono=True
            )
            yield AudioChunk(
                chunk_index=idx,
                core_start=core_start,
                core_end=core_end,
                read_start=read_start,
                read_end=read_start + len(samples) / float(sr),
                samples=samples,
                sample_rate=sr,
            )
            idx += 1
            core_start = core_end
        return

    # Sequential bounded ffmpeg pipe for MP3/AAC/M4A/etc.
    if not has_ffmpeg():
        raise RuntimeError(f"ffmpeg is required to stream compressed audio: {path.name}")

    pipe_start = max(0.0, start_at_sec - overlap_sec)
    cmd = ["ffmpeg", "-nostdin", "-v", "error"]
    if pipe_start > 0.0:
        cmd.extend(["-ss", f"{pipe_start:.6f}"])
    cmd.extend(["-i", str(path)])
    if max_duration_sec is not None:
        cmd.extend(["-t", f"{(total_dur - pipe_start) + overlap_sec:.6f}"])
    cmd.extend(
        [
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-f",
            "f32le",
            "pipe:1",
        ]
    )

    chunk_frames = max(1, int(round(chunk_sec * target_sr)))
    overlap_frames = int(round(overlap_sec * target_sr))
    bytes_per_sample = 4
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    try:
        # Read sequentially into a bounded rolling buffer: [left_ctx | core | right_ctx]
        buf = np.zeros(0, dtype=np.float32)
        buf_start_sample = int(round(pipe_start * target_sr))
        eof = False

        def _fill_to(needed_samples: int) -> None:
            nonlocal buf, eof
            while not eof and len(buf) < needed_samples:
                want = max(target_sr * 4, needed_samples - len(buf))
                raw = proc.stdout.read(want * bytes_per_sample)
                if not raw:
                    eof = True
                    break
                usable = (len(raw) // bytes_per_sample) * bytes_per_sample
                if usable:
                    piece = np.frombuffer(raw[:usable], dtype="<f4").copy()
                    buf = np.concatenate([buf, piece]) if len(buf) else piece

        idx = int(math.floor(start_at_sec / chunk_sec))
        core_start_sample = int(round(start_at_sec * target_sr))
        max_end_sample = int(round(total_dur * target_sr))

        while core_start_sample < max_end_sample:
            core_end_sample = min(max_end_sample, core_start_sample + chunk_frames)
            read_start_sample = max(buf_start_sample, core_start_sample - overlap_frames)
            read_end_sample = min(max_end_sample, core_end_sample + overlap_frames)
            rel_start = max(0, read_start_sample - buf_start_sample)
            rel_end = max(rel_start, read_end_sample - buf_start_sample)
            _fill_to(rel_end)
            actual_end = min(len(buf), rel_end)
            if actual_end <= rel_start:
                break
            window = buf[rel_start:actual_end].copy()
            actual_read_start = (buf_start_sample + rel_start) / float(target_sr)
            actual_read_end = actual_read_start + len(window) / float(target_sr)
            actual_core_end = min(core_end_sample / float(target_sr), actual_read_end)
            if actual_core_end <= core_start_sample / float(target_sr):
                break
            yield AudioChunk(
                chunk_index=idx,
                core_start=core_start_sample / float(target_sr),
                core_end=actual_core_end,
                read_start=actual_read_start,
                read_end=actual_read_end,
                samples=window,
                sample_rate=target_sr,
            )
            idx += 1
            core_start_sample = core_end_sample
            # Drop samples older than next chunk's left overlap to keep RAM strictly bounded
            keep_from_sample = max(buf_start_sample, core_start_sample - overlap_frames)
            drop = max(0, min(len(buf), keep_from_sample - buf_start_sample))
            if drop > 0:
                buf = buf[drop:].copy()
                buf_start_sample += drop
            if eof and core_start_sample >= buf_start_sample + len(buf):
                break
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _power_spectrum_stats(mono: np.ndarray, sr: int) -> Dict[str, object]:
    """Compute Welch-averaged power spectrum features using pure numpy FFT."""
    n = len(mono)
    n_fft = min(2048, max(256, 1 << int(math.floor(math.log2(max(256, min(n, 2048)))))))
    hop = max(64, n_fft // 2)
    if n < n_fft:
        padded = np.zeros(n_fft, dtype=np.float64)
        padded[:n] = mono
        frames = padded[None, :]
    else:
        starts = range(0, n - n_fft + 1, hop)
        frames = np.stack([mono[s : s + n_fft] for s in starts], axis=0).astype(np.float64)

    win = np.hanning(n_fft)[None, :]
    spec = np.fft.rfft(frames * win, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2)  # (F, B)
    frame_energy = power.sum(axis=1)
    if len(frame_energy) > 2:
        active_mask = frame_energy >= np.percentile(frame_energy, 30) * 0.5
        if np.any(active_mask):
            active_power = power[active_mask]
        else:
            active_power = power
    else:
        active_power = power

    mean_power = active_power.mean(axis=0) + 1e-18
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    total_power = float(mean_power.sum())

    centroid = float(np.sum(freqs * mean_power) / total_power)
    cum = np.cumsum(mean_power) / total_power
    rolloff_idx = int(np.searchsorted(cum, 0.85))
    rolloff_hz = float(freqs[min(rolloff_idx, len(freqs) - 1)])

    bands: Dict[str, float] = {}
    for name, lo, hi in BAND_EDGES_HZ:
        mask = (freqs >= lo) & (freqs < hi)
        bands[name] = float(mean_power[mask].sum() / total_power) if np.any(mask) else 0.0

    low_energy = bands["bass_80_250"] + bands["low_mid_250_500"]
    high_energy = bands["presence_2000_4000"] + bands["brilliance_4000_8000"]
    spectral_balance_db = _db((high_energy + 1e-12) / (low_energy + 1e-12))

    # Spectral flatness & entropy for heuristic music/overlap indicators
    norm_p = mean_power / total_power
    spectral_entropy = float(-np.sum(norm_p * np.log2(norm_p + 1e-18)) / max(1.0, math.log2(len(norm_p))))
    geo_mean = float(np.exp(np.mean(np.log(mean_power + 1e-18))))
    arith_mean = float(np.mean(mean_power))
    spectral_flatness = float(geo_mean / max(arith_mean, 1e-18))

    # Frame-to-frame spectral flux (normalized)
    if len(power) >= 2:
        p_norm = power / np.maximum(power.sum(axis=1, keepdims=True), 1e-18)
        flux = float(np.mean(np.sqrt(np.sum(np.diff(p_norm, axis=0) ** 2, axis=1))))
    else:
        flux = 0.0

    return {
        "spectral_centroid_hz": centroid,
        "spectral_rolloff_85_hz": rolloff_hz,
        "band_energy_ratio": bands,
        "spectral_balance_db": spectral_balance_db,
        "spectral_entropy": spectral_entropy,
        "spectral_flatness": spectral_flatness,
        "spectral_flux": flux,
    }


def _estimate_reverb_music_overlap(
    env_10ms: np.ndarray,
    frame_db_20ms: np.ndarray,
    spec: Dict[str, object],
    silence_fraction: float,
    noise_floor_db: float,
    speech_loudness_db: float,
) -> Dict[str, object]:
    """Heuristic acoustic indicators for reverb, background music, and overlapping speech.

    Always flagged as estimated review signals — never ground truth proof.
    """
    snr_est = speech_loudness_db - noise_floor_db

    # 1) Reverb indicator: slow post-peak energy decay + sustained mid-lag envelope autocorrelation
    reverb_score = 0.0
    if len(env_10ms) >= 30 and float(env_10ms.max()) > 1e-4:
        e_norm = env_10ms / (float(env_10ms.max()) + 1e-12)
        e_db = 20.0 * np.log10(np.maximum(e_norm, 1e-6))
        # Measure how fast energy drops after local peaks (an acoustic dry voice drops steeply)
        drops = []
        for i in range(2, len(e_db) - 12):
            if e_db[i] > -12.0 and e_db[i] >= e_db[i - 1] and e_db[i] >= e_db[i + 1]:
                tail_drop = float(e_db[i] - np.min(e_db[i + 1 : i + 12]))
                drops.append(tail_drop)
        # Lag autocorrelation at 50-150ms on zero-mean envelope
        e_c = e_norm - float(np.mean(e_norm))
        denom = float(np.dot(e_c, e_c)) + 1e-12
        ac_vals = [float(np.dot(e_c[:-lag], e_c[lag:]) / denom) for lag in range(5, min(16, len(e_c) // 2))]
        mean_ac = float(np.mean(ac_vals)) if ac_vals else 0.0
        # Dry speech has sharp drops (>15 dB) and low lag autocorrelation; heavy reverb smears both
        if drops:
            med_drop = float(np.median(drops))
            slow_decay = max(0.0, min(1.0, (14.0 - med_drop) / 14.0))
        else:
            slow_decay = 0.0
        ac_term = max(0.0, min(1.0, (mean_ac - 0.35) / 0.5))
        reverb_score = float(np.clip(0.55 * slow_decay + 0.45 * ac_term, 0.0, 1.0))

    # 2) Background music indicator: elevated steady noise floor + tonal/sustained low/mid bed
    music_score = 0.0
    if len(frame_db_20ms) >= 10:
        p10 = float(np.percentile(frame_db_20ms, 10))
        p50 = float(np.percentile(frame_db_20ms, 50))
        floor_elevated = max(0.0, min(1.0, (p10 - (-40.0)) / 20.0))
        low_contrast = max(0.0, min(1.0, (16.0 - snr_est) / 14.0))
        low_flux = max(0.0, min(1.0, (0.28 - float(spec["spectral_flux"])) / 0.22))
        tonality = max(0.0, min(1.0, 1.0 - float(spec["spectral_flatness"]) * 2.5))
        bass_bed = float(spec["band_energy_ratio"]["bass_80_250"]) + float(spec["band_energy_ratio"]["sub_bass_0_80"])
        bass_term = max(0.0, min(1.0, (bass_bed - 0.15) / 0.35))
        if p50 > -45.0:
            music_score = float(
                np.clip(
                    0.35 * floor_elevated + 0.25 * low_contrast + 0.20 * tonality + 0.10 * low_flux + 0.10 * bass_term,
                    0.0,
                    1.0,
                )
            )

    # 3) Overlapping speech indicator: dense continuous speech across vocal bands with high entropy & flux
    overlap_score = 0.0
    if len(frame_db_20ms) >= 15 and speech_loudness_db > -40.0:
        bands = spec["band_energy_ratio"]
        vocal_spread = min(
            1.0,
            sum(1 for k in ("bass_80_250", "low_mid_250_500", "mid_500_2000", "presence_2000_4000") if bands[k] > 0.12)
            / 4.0,
        )
        no_pause = max(0.0, min(1.0, (0.06 - silence_fraction) / 0.06))
        entropy_term = max(0.0, min(1.0, (float(spec["spectral_entropy"]) - 0.52) / 0.35))
        flux_term = max(0.0, min(1.0, (float(spec["spectral_flux"]) - 0.22) / 0.30))
        overlap_score = float(
            np.clip(0.35 * vocal_spread + 0.25 * no_pause + 0.20 * entropy_term + 0.20 * flux_term, 0.0, 1.0)
        )

    return {
        "reverb_indicator": round(reverb_score, 4),
        "reverb_suspected": bool(reverb_score >= 0.62),
        "background_music_indicator": round(music_score, 4),
        "background_music_suspected": bool(music_score >= 0.60),
        "overlap_speech_indicator": round(overlap_score, 4),
        "overlap_speech_suspected": bool(overlap_score >= 0.72),
    }


def analyze_clip_audio(wav: np.ndarray, sr: int) -> Dict[str, object]:
    """Compute full per-clip quality & mic diagnostics, separating measured vs estimated."""
    arr = np.asarray(wav, dtype=np.float32)
    channels = int(arr.shape[1]) if arr.ndim == 2 else 1
    mono = arr.mean(axis=1) if arr.ndim == 2 else arr.reshape(-1)
    sr = int(sr)
    if len(mono) == 0 or not np.isfinite(mono).all():
        raise ValueError("Empty or nonfinite audio waveform")

    duration_sec = float(len(mono) / max(1, sr))
    rms = float(np.sqrt(np.mean(mono ** 2)))
    peak = float(np.max(np.abs(mono)))
    clipping_count = int(np.count_nonzero(np.abs(arr) >= 0.999))
    clipping_rate = float(clipping_count / max(1, arr.size))
    rms_db = _amp_db(rms)
    peak_db = _amp_db(peak)
    crest_factor_db = float(peak_db - rms_db)
    dc_offset = float(np.mean(mono))

    # 10ms envelope for head/tail silence & edge checks
    hop10 = max(1, int(round(sr * 0.01)))
    n10 = len(mono) // hop10
    if n10 > 0:
        env10 = np.sqrt(np.mean(mono[: n10 * hop10].reshape(n10, hop10) ** 2, axis=1))
        active_thresh = max(0.002, float(env10.max()) * 0.03)
        active = np.flatnonzero(env10 > active_thresh)
        head_silence_sec = float(active[0] * 0.01) if len(active) else duration_sec
        tail_silence_sec = float((len(env10) - active[-1] - 1) * 0.01) if len(active) else 0.0
        silence_fraction = float(np.mean(env10 < 0.002))
    else:
        env10 = np.array([rms], dtype=np.float32)
        head_silence_sec = duration_sec if rms < 0.002 else 0.0
        tail_silence_sec = 0.0
        silence_fraction = 1.0 if rms < 0.002 else 0.0

    edge_len = min(len(mono), hop10 * 3)
    edge_start_rms = float(np.sqrt(np.mean(mono[:edge_len] ** 2)))
    edge_end_rms = float(np.sqrt(np.mean(mono[-edge_len:] ** 2)))

    # 20ms frames for noise floor & speech loudness estimation
    hop20 = max(1, int(round(sr * 0.02)))
    n20 = len(mono) // hop20
    if n20 >= 2:
        frames20 = mono[: n20 * hop20].reshape(n20, hop20)
        levels20 = 10.0 * np.log10(np.mean(frames20 ** 2, axis=1) + 1e-12)
    else:
        levels20 = np.array([_db(rms ** 2)], dtype=np.float64)
    noise_floor_db, speech_loudness_db = [float(v) for v in np.percentile(levels20, [10, 90])]
    dynamic_range_db = float(speech_loudness_db - noise_floor_db)

    # 100ms active speech level variation & sudden step changes
    hop100 = max(1, int(round(sr * 0.1)))
    n100 = len(mono) // hop100
    if n100 >= 2:
        db100 = 10.0 * np.log10(
            np.mean(mono[: n100 * hop100].reshape(n100, hop100) ** 2, axis=1) + 1e-12
        )
        active100 = db100[db100 > max(-55.0, float(np.percentile(db100, 90)) - 25.0)]
        intra_range_db = float(np.ptp(np.percentile(active100, [10, 90]))) if len(active100) >= 2 else 0.0
        # 200ms step jump detector
        hop200 = max(1, int(round(sr * 0.2)))
        n200 = len(mono) // hop200
        if n200 >= 2:
            db200 = 10.0 * np.log10(
                np.mean(mono[: n200 * hop200].reshape(n200, hop200) ** 2, axis=1) + 1e-12
            )
            act200 = db200[db200 > max(-55.0, float(np.percentile(db200, 90)) - 25.0)]
            max_step_change_db = float(np.max(np.abs(np.diff(act200)))) if len(act200) >= 2 else 0.0
        else:
            max_step_change_db = 0.0
    else:
        intra_range_db = 0.0
        max_step_change_db = 0.0

    spec = _power_spectrum_stats(mono, sr)
    heuristics = _estimate_reverb_music_overlap(
        env10, levels20, spec, silence_fraction, noise_floor_db, speech_loudness_db
    )

    conservative_gain_db = float(min(6.0, -20.0 - speech_loudness_db, -2.0 - peak_db))

    measured = {
        "sample_rate": sr,
        "channels": channels,
        "duration_sec": round(duration_sec, 6),
        "rms": rms,
        "rms_db": round(rms_db, 3),
        "peak": peak,
        "peak_db": round(peak_db, 3),
        "clipping_count": clipping_count,
        "clipping_rate": clipping_rate,
        "crest_factor_db": round(crest_factor_db, 3),
        "head_silence_sec": round(head_silence_sec, 4),
        "tail_silence_sec": round(tail_silence_sec, 4),
        "silence_fraction": round(silence_fraction, 4),
        "edge_start_rms": edge_start_rms,
        "edge_start_rms_db": round(_amp_db(edge_start_rms), 3),
        "edge_end_rms": edge_end_rms,
        "edge_end_rms_db": round(_amp_db(edge_end_rms), 3),
        "spectral_centroid_hz": round(float(spec["spectral_centroid_hz"]), 2),
        "spectral_rolloff_85_hz": round(float(spec["spectral_rolloff_85_hz"]), 2),
        "band_energy_ratio": {k: round(float(v), 6) for k, v in spec["band_energy_ratio"].items()},
        "spectral_balance_db": round(float(spec["spectral_balance_db"]), 3),
        "intra_utterance_level_range_db": round(intra_range_db, 3),
        "max_step_level_change_db": round(max_step_change_db, 3),
        "dc_offset": round(dc_offset, 6),
    }

    estimated = {
        "noise_floor_db": round(noise_floor_db, 3),
        "speech_loudness_db": round(speech_loudness_db, 3),
        "dynamic_range_db": round(dynamic_range_db, 3),
        "snr_estimate_db": round(dynamic_range_db, 3),
        **heuristics,
        "conservative_gain_db": round(conservative_gain_db, 3),
        "is_estimated_only": True,
        "estimated_metric_names": list(ESTIMATED_METRIC_NAMES),
        "notes": "Estimated metrics are heuristic review signals, never acoustic ground truth.",
    }

    flags: List[str] = []
    hard_errors: List[str] = []
    if speech_loudness_db < -45.0 or rms < 0.002:
        hard_errors.append("silence_or_clipping")
        flags.append("silent_audio")
    if clipping_rate > 0.005:
        if "silence_or_clipping" not in hard_errors:
            hard_errors.append("silence_or_clipping")
        flags.append("severe_clipping")
    elif clipping_count > 0:
        flags.append("clipping_detected")

    if dynamic_range_db < 12.0 and "silent_audio" not in flags:
        flags.append("check_music_noise_or_continuous_speech")
    if noise_floor_db > -36.0 and "silent_audio" not in flags:
        flags.append("high_noise_floor")
    if max(float(levels20[0]), float(levels20[-1])) > speech_loudness_db - 8.0 and "silent_audio" not in flags:
        flags.append("check_cut_boundary")
    if edge_start_rms > max(0.01, rms * 0.3) and "silent_audio" not in flags:
        flags.append("possible_cut_start")
    if edge_end_rms > max(0.01, rms * 0.3) and "silent_audio" not in flags:
        flags.append("possible_cut_end")
    if head_silence_sec > 0.8 and "silent_audio" not in flags:
        flags.append("long_head_silence")
    if tail_silence_sec > 0.8 and "silent_audio" not in flags:
        flags.append("long_tail_silence")
    if intra_range_db > 15.0 or max_step_change_db > 8.0:
        flags.append("check_level_change")
    if heuristics["reverb_suspected"]:
        flags.append("reverb_suspected")
    if heuristics["background_music_suspected"]:
        flags.append("background_music_suspected")
    if heuristics["overlap_speech_suspected"]:
        flags.append("overlap_speech_suspected")

    return {
        "measured": measured,
        "estimated": estimated,
        "flags": list(dict.fromkeys(flags)),
        "hard_errors": list(dict.fromkeys(hard_errors)),
    }


def _quantile_summary(values: Sequence[float]) -> Dict[str, Optional[float]]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"p10": None, "median": None, "p90": None, "mean": None}
    arr = np.asarray(clean, dtype=np.float64)
    p10, med, p90 = np.percentile(arr, [10, 50, 90])
    return {
        "p10": round(float(p10), 4),
        "median": round(float(med), 4),
        "p90": round(float(p90), 4),
        "mean": round(float(np.mean(arr)), 4),
    }


def summarize_source_diagnostics(
    source_name: str,
    clip_diagnostics: Sequence[Dict[str, object]],
    source_info: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Aggregate per-clip/per-window diagnostics for one recording independently."""
    measured_items = [d["measured"] for d in clip_diagnostics if "measured" in d]
    estimated_items = [d["estimated"] for d in clip_diagnostics if "estimated" in d]
    n = len(measured_items)

    band_medians: Dict[str, Optional[float]] = {}
    for band_name, _, _ in BAND_EDGES_HZ:
        vals = [m["band_energy_ratio"][band_name] for m in measured_items if band_name in m.get("band_energy_ratio", {})]
        band_medians[band_name] = round(float(np.median(vals)), 6) if vals else None

    total_clipping_count = sum(int(m.get("clipping_count", 0)) for m in measured_items)
    measured_summary = {
        "analyzed_windows_or_clips": n,
        "source_sample_rate": source_info.get("sample_rate") if source_info else (measured_items[0]["sample_rate"] if n else None),
        "source_channels": source_info.get("channels") if source_info else (measured_items[0]["channels"] if n else None),
        "source_duration_sec": source_info.get("duration_sec") if source_info else None,
        "source_codec": source_info.get("codec_name") if source_info else None,
        "rms_db": _quantile_summary([m["rms_db"] for m in measured_items]),
        "peak_db": _quantile_summary([m["peak_db"] for m in measured_items]),
        "clipping_count_total": total_clipping_count,
        "clipping_rate": _quantile_summary([m["clipping_rate"] for m in measured_items]),
        "spectral_centroid_hz": _quantile_summary([m["spectral_centroid_hz"] for m in measured_items]),
        "spectral_rolloff_85_hz": _quantile_summary([m["spectral_rolloff_85_hz"] for m in measured_items]),
        "spectral_balance_db": _quantile_summary([m["spectral_balance_db"] for m in measured_items]),
        "band_energy_ratio_median": band_medians,
        "head_silence_sec": _quantile_summary([m["head_silence_sec"] for m in measured_items]),
        "tail_silence_sec": _quantile_summary([m["tail_silence_sec"] for m in measured_items]),
        "intra_utterance_level_range_db": _quantile_summary([m["intra_utterance_level_range_db"] for m in measured_items]),
        "max_step_level_change_db": _quantile_summary([m["max_step_level_change_db"] for m in measured_items]),
    }

    reverb_rate = float(np.mean([bool(e["reverb_suspected"]) for e in estimated_items])) if estimated_items else 0.0
    music_rate = float(np.mean([bool(e["background_music_suspected"]) for e in estimated_items])) if estimated_items else 0.0
    overlap_rate = float(np.mean([bool(e["overlap_speech_suspected"]) for e in estimated_items])) if estimated_items else 0.0
    estimated_summary = {
        "noise_floor_db": _quantile_summary([e["noise_floor_db"] for e in estimated_items]),
        "speech_loudness_db": _quantile_summary([e["speech_loudness_db"] for e in estimated_items]),
        "dynamic_range_db": _quantile_summary([e["dynamic_range_db"] for e in estimated_items]),
        "snr_estimate_db": _quantile_summary([e["snr_estimate_db"] for e in estimated_items]),
        "reverb_indicator": _quantile_summary([e["reverb_indicator"] for e in estimated_items]),
        "reverb_suspected_rate": round(reverb_rate, 4),
        "background_music_indicator": _quantile_summary([e["background_music_indicator"] for e in estimated_items]),
        "background_music_suspected_rate": round(music_rate, 4),
        "overlap_speech_indicator": _quantile_summary([e["overlap_speech_indicator"] for e in estimated_items]),
        "overlap_speech_suspected_rate": round(overlap_rate, 4),
        "is_estimated_only": True,
        "notes": "Per-source estimates summarize heuristic indicators only; listen before enabling cleaning or excluding a source.",
    }

    warnings: List[str] = []
    med_snr = estimated_summary["snr_estimate_db"]["median"]
    med_clip = measured_summary["clipping_rate"]["median"]
    if med_clip is not None and med_clip > 0.002:
        warnings.append("frequent_clipping_source")
    if med_snr is not None and med_snr < 12.0:
        warnings.append("low_estimated_snr_source")
    if music_rate > 0.25:
        warnings.append("frequent_background_music_suspected")
    if reverb_rate > 0.25:
        warnings.append("frequent_reverb_suspected")
    if overlap_rate > 0.20:
        warnings.append("frequent_overlap_speech_suspected")

    # Never default to blanket aggressive EQ/compressor/denoise
    advisory_cleaning = "none"
    if "low_estimated_snr_source" in warnings or "frequent_background_music_suspected" in warnings:
        advisory_cleaning = "manual_listen_before_optional_source_denoise_or_exclude"

    return {
        "source": source_name,
        "measured": measured_summary,
        "estimated": estimated_summary,
        "warnings": warnings,
        "recommended_default_cleaning": "none",
        "advisory_review_action": advisory_cleaning,
    }


def analyze_source_file(
    path: Path,
    *,
    window_sec: float = 15.0,
    max_windows: int = 24,
    target_sr: int = 24000,
) -> Dict[str, object]:
    """Analyze one source file independently using bounded read-only sampled windows."""
    path = Path(path)
    info = probe_audio_info(path)
    dur = float(info["duration_sec"])
    if dur <= 0:
        raise ValueError(f"Audio duration is zero: {path}")

    n_windows = max(1, min(int(max_windows), max(1, int(math.ceil(dur / max(1.0, window_sec))))))
    if n_windows == 1 or dur <= window_sec:
        starts = [0.0]
    else:
        max_start = max(0.0, dur - window_sec)
        starts = [float(v) for v in np.linspace(0.0, max_start, n_windows)]

    window_diags: List[Dict[str, object]] = []
    for s0 in starts:
        s1 = min(dur, s0 + window_sec)
        wav, sr = read_audio_segment(path, s0, s1, target_sr=target_sr, mono=True)
        if len(wav) < max(64, sr // 5):
            continue
        window_diags.append(analyze_clip_audio(wav, sr))

    summary = summarize_source_diagnostics(path.name, window_diags, source_info=info)
    summary["sampling_strategy"] = {
        "mode": "bounded_read_only_windows",
        "window_sec": float(window_sec),
        "windows_sampled": len(window_diags),
        "full_file_loaded_into_ram": False,
    }
    return summary


def compare_source_mic_profiles(source_reports: Dict[str, Dict[str, object]]) -> Dict[str, object]:
    """Compare spectral & level profiles across sources to flag distinct microphones."""
    names = sorted(source_reports.keys())
    pairwise: Dict[str, Dict[str, object]] = {}
    any_distinct = False

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_name, b_name = names[i], names[j]
            a_m = source_reports[a_name].get("measured", {})
            b_m = source_reports[b_name].get("measured", {})
            a_e = source_reports[a_name].get("estimated", {})
            b_e = source_reports[b_name].get("estimated", {})

            c_a = (a_m.get("spectral_centroid_hz") or {}).get("median")
            c_b = (b_m.get("spectral_centroid_hz") or {}).get("median")
            bal_a = (a_m.get("spectral_balance_db") or {}).get("median")
            bal_b = (b_m.get("spectral_balance_db") or {}).get("median")
            nf_a = (a_e.get("noise_floor_db") or {}).get("median")
            nf_b = (b_e.get("noise_floor_db") or {}).get("median")
            rms_a = (a_m.get("rms_db") or {}).get("median")
            rms_b = (b_m.get("rms_db") or {}).get("median")

            centroid_diff = abs(c_a - c_b) if (c_a is not None and c_b is not None) else None
            balance_diff = abs(bal_a - bal_b) if (bal_a is not None and bal_b is not None) else None
            floor_diff = abs(nf_a - nf_b) if (nf_a is not None and nf_b is not None) else None
            rms_diff = abs(rms_a - rms_b) if (rms_a is not None and rms_b is not None) else None

            bands_a = a_m.get("band_energy_ratio_median") or {}
            bands_b = b_m.get("band_energy_ratio_median") or {}
            band_keys = [k for k, _, _ in BAND_EDGES_HZ if bands_a.get(k) is not None and bands_b.get(k) is not None]
            if band_keys:
                va = np.asarray([bands_a[k] for k in band_keys], dtype=np.float64)
                vb = np.asarray([bands_b[k] for k in band_keys], dtype=np.float64)
                band_cos = float(np.dot(va, vb) / max(np.linalg.norm(va) * np.linalg.norm(vb), 1e-12))
                band_dist = float(1.0 - band_cos)
            else:
                band_dist = None

            distinct = bool(
                (centroid_diff is not None and centroid_diff >= 350.0)
                or (balance_diff is not None and balance_diff >= 4.5)
                or (band_dist is not None and band_dist >= 0.12)
                or (floor_diff is not None and floor_diff >= 6.0)
            )
            if distinct:
                any_distinct = True

            pairwise[f"{a_name}__vs__{b_name}"] = {
                "sources": [a_name, b_name],
                "centroid_diff_hz": round(centroid_diff, 2) if centroid_diff is not None else None,
                "spectral_balance_diff_db": round(balance_diff, 3) if balance_diff is not None else None,
                "band_cosine_distance": round(band_dist, 4) if band_dist is not None else None,
                "noise_floor_diff_db": round(floor_diff, 3) if floor_diff is not None else None,
                "rms_diff_db": round(rms_diff, 3) if rms_diff is not None else None,
                "distinct_mic_profile_suspected": distinct,
                "note": "Spectral/level differences can reflect microphone, room, or music changes — not proof of a different speaker.",
            }

    return {
        "sources_compared": names,
        "distinct_mic_profiles_detected": any_distinct,
        "pairwise": pairwise,
    }


def compute_acoustic_fingerprint(
    wav: np.ndarray,
    sr: int,
    *,
    n_slices: int = 8,
    n_bands: int = 8,
) -> Dict[str, object]:
    """Sample-rate-invariant & gain-invariant acoustic fingerprint for cross-source duplicate detection."""
    arr = np.asarray(wav, dtype=np.float32)
    mono = arr.mean(axis=1) if arr.ndim == 2 else arr.reshape(-1)
    if len(mono) < 64:
        vec = [0.0] * (n_slices * n_bands)
        return {"hash": "0" * 16, "vector": vec, "duration_sec": round(len(mono) / max(1, int(sr)), 3)}

    # Trim leading/trailing near-silence so slight boundary shifts still match
    peak = float(np.max(np.abs(mono)))
    if peak > 1e-5:
        active = np.flatnonzero(np.abs(mono) >= peak * 0.05)
        if len(active) >= 64:
            mono = mono[active[0] : active[-1] + 1]

    # Log-spaced frequency bands between 120 Hz and min(4000 Hz, Nyquist*0.95)
    sr = int(sr)
    hi_max = min(4000.0, sr * 0.475)
    edges = np.geomspace(120.0, max(240.0, hi_max), n_bands + 1)

    grid = np.zeros((n_slices, n_bands), dtype=np.float64)
    slice_len = max(32, len(mono) // n_slices)
    for s in range(n_slices):
        seg = mono[s * slice_len : (s + 1) * slice_len if s < n_slices - 1 else len(mono)]
        if len(seg) < 16:
            continue
        win = np.hanning(len(seg))
        spec = np.abs(np.fft.rfft(seg * win)) ** 2
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
        for b in range(n_bands):
            mask = (freqs >= edges[b]) & (freqs < edges[b + 1])
            energy = float(spec[mask].mean()) if np.any(mask) else 0.0
            grid[s, b] = math.log10(energy + 1e-12)

    # Zero-mean, unit-norm normalization makes vector gain-invariant
    flat = grid.reshape(-1)
    flat = flat - float(np.mean(flat))
    norm = float(np.linalg.norm(flat))
    if norm > 1e-9:
        flat = flat / norm

    # Perceptual sign hash over adjacent time/band differences
    bits = []
    for s in range(n_slices - 1):
        for b in range(n_bands):
            bits.append("1" if grid[s + 1, b] >= grid[s, b] else "0")
    for s in range(n_slices):
        for b in range(n_bands - 1):
            bits.append("1" if grid[s, b + 1] >= grid[s, b] else "0")
    bit_str = "".join(bits)
    fp_hash = hashlib.sha256(bit_str.encode("ascii")).hexdigest()[:16]

    return {
        "hash": fp_hash,
        "vector": [round(float(v), 5) for v in flat],
        "duration_sec": round(len(mono) / float(sr), 3),
    }


def acoustic_similarity(fp_a: Optional[Dict[str, object]], fp_b: Optional[Dict[str, object]]) -> float:
    """Cosine similarity in [-1, 1] between two acoustic fingerprints."""
    if not fp_a or not fp_b:
        return 0.0
    va = np.asarray(fp_a.get("vector") or [], dtype=np.float64)
    vb = np.asarray(fp_b.get("vector") or [], dtype=np.float64)
    if len(va) == 0 or len(va) != len(vb):
        return 0.0
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(va, vb) / denom)


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze per-source audio quality and microphone profiles.")
    ap.add_argument("sources", nargs="+", type=Path, help="One or more audio files to analyze read-only.")
    ap.add_argument("--window-sec", type=float, default=15.0)
    ap.add_argument("--max-windows", type=int, default=24)
    ap.add_argument("--target-sr", type=int, default=24000)
    ap.add_argument("--output", type=Path, help="Optional JSON report path.")
    args = ap.parse_args()

    reports = {}
    for src in args.sources:
        reports[src.name] = analyze_source_file(
            src,
            window_sec=args.window_sec,
            max_windows=args.max_windows,
            target_sr=args.target_sr,
        )
    bundle = {
        "sources": reports,
        "mic_comparison": compare_source_mic_profiles(reports),
    }
    if args.output:
        write_json(args.output, bundle)
    print(json.dumps(bundle, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
