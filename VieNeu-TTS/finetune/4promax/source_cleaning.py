"""Per-source optional noise handling configuration & external enhancer hooks.

Policy:
- NEVER apply blanket aggressive EQ, compression, or denoising across all sources.
- Preserve natural narrator timbre, breaths, and sustained utterance endings.
- Allow excluding a low-quality source cleanly with explicit audit trail.
- External enhancers (Demucs, DeepFilterNet, SpeechBrain) are OPTIONAL hooks with
  official repository metadata ONLY: never auto-downloaded, never auto-installed,
  and never faked when unavailable.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from common import write_json

ALLOWED_MODES = (
    "none",
    "gentle_gain_only",
    "gentle_highpass",
    "external_demucs",
    "external_deepfilternet",
    "external_speechbrain",
)

EXTERNAL_ENHANCERS: Dict[str, Dict[str, object]] = {
    "demucs": {
        "name": "Demucs",
        "official_url": "https://github.com/facebookresearch/demucs",
        "python_module": "demucs",
        "cli_binary": "demucs",
        "purpose": "Optional music/vocal source separation when a specific recording has background music.",
        "auto_install_supported": False,
        "auto_download_supported": False,
        "caution": "Vocal separation can leave subtle artifacts or trim soft breaths; always listen A/B before adopting.",
    },
    "deepfilternet": {
        "name": "DeepFilterNet",
        "official_url": "https://github.com/Rikorose/DeepFilterNet",
        "python_module": "df",
        "cli_binary": "deepFilter",
        "purpose": "Optional stationary noise suppression for a single noisy microphone source.",
        "auto_install_supported": False,
        "auto_download_supported": False,
        "caution": "Aggressive suppression can damp breaths and sustained phrase endings; verify by ear.",
    },
    "speechbrain": {
        "name": "SpeechBrain",
        "official_url": "https://github.com/speechbrain/speechbrain",
        "python_module": "speechbrain",
        "cli_binary": None,
        "purpose": "Optional speech enhancement or auxiliary speaker verification toolkit.",
        "auto_install_supported": False,
        "auto_download_supported": False,
        "caution": "Requires user-supplied local/pretrained checkpoints; never auto-downloaded by this pipeline.",
    },
}


@dataclass
class SourceCleaningPolicy:
    """Cleaning and inclusion policy for one specific recording source."""

    source: str
    mode: str = "none"
    exclude: bool = False
    exclude_reason: str = ""
    highpass_hz: float = 60.0
    max_gain_db: float = 6.0
    preserve_breaths: bool = True
    preserve_sustained_endings: bool = True
    notes: str = ""

    def validate(self) -> None:
        if self.mode not in ALLOWED_MODES:
            raise ValueError(f"Unsupported cleaning mode for {self.source}: {self.mode!r}")
        if not (20.0 <= float(self.highpass_hz) <= 120.0):
            raise ValueError("gentle_highpass cutoff must stay within 20-120 Hz to avoid altering vocal body")
        if not (0.0 <= float(self.max_gain_db) <= 12.0):
            raise ValueError("max_gain_db must stay within 0-12 dB")
        if self.exclude and not self.exclude_reason.strip():
            raise ValueError(f"Excluded source {self.source!r} must include a non-empty exclude_reason")


@dataclass
class CleaningConfigBundle:
    """Per-source cleaning configuration (explicitly rejects blanket processing)."""

    per_source: Dict[str, SourceCleaningPolicy] = field(default_factory=dict)
    no_blanket_processing: bool = True
    schema_version: int = 1

    def policy_for(self, source_name: str) -> SourceCleaningPolicy:
        if source_name in self.per_source:
            return self.per_source[source_name]
        return SourceCleaningPolicy(source=source_name, mode="none")

    def to_dict(self) -> Dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "no_blanket_processing": True,
            "per_source": {k: asdict(v) for k, v in self.per_source.items()},
            "external_enhancers": EXTERNAL_ENHANCERS,
        }


def load_cleaning_config(path: Optional[Path]) -> CleaningConfigBundle:
    """Load per-source cleaning config JSON. Rejects blanket global denoise/EQ flags."""
    if path is None:
        return CleaningConfigBundle()
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if data.get("apply_to_all") or data.get("blanket_denoise") or data.get("blanket_eq"):
        raise ValueError(
            "Blanket EQ/compressor/denoise across all sources is prohibited; configure each source individually."
        )
    raw_map = data.get("per_source", data if isinstance(data, dict) else {})
    policies: Dict[str, SourceCleaningPolicy] = {}
    for source_name, cfg in raw_map.items():
        if source_name in ("schema_version", "no_blanket_processing", "external_enhancers"):
            continue
        if not isinstance(cfg, dict):
            raise ValueError(f"Invalid per-source config for {source_name!r}")
        policy = SourceCleaningPolicy(
            source=source_name,
            mode=str(cfg.get("mode", "none")),
            exclude=bool(cfg.get("exclude", False)),
            exclude_reason=str(cfg.get("exclude_reason", "")),
            highpass_hz=float(cfg.get("highpass_hz", 60.0)),
            max_gain_db=float(cfg.get("max_gain_db", 6.0)),
            preserve_breaths=bool(cfg.get("preserve_breaths", True)),
            preserve_sustained_endings=bool(cfg.get("preserve_sustained_endings", True)),
            notes=str(cfg.get("notes", "")),
        )
        policy.validate()
        policies[source_name] = policy
    return CleaningConfigBundle(per_source=policies)


def save_cleaning_config(path: Path, bundle: CleaningConfigBundle) -> None:
    for policy in bundle.per_source.values():
        policy.validate()
    write_json(path, bundle.to_dict())


def check_enhancer_availability(tool_name: str) -> Dict[str, object]:
    """Check whether an optional external enhancer is locally installed without downloading anything."""
    key = tool_name.lower().replace("external_", "")
    if key not in EXTERNAL_ENHANCERS:
        raise ValueError(f"Unknown external enhancer: {tool_name!r}")
    meta = EXTERNAL_ENHANCERS[key]
    py_mod = str(meta["python_module"])
    cli_bin = meta.get("cli_binary")
    mod_spec = importlib.util.find_spec(py_mod)
    cli_path = shutil.which(str(cli_bin)) if cli_bin else None
    available = bool(mod_spec is not None or cli_path is not None)
    return {
        "tool": key,
        "name": meta["name"],
        "official_url": meta["official_url"],
        "available": available,
        "python_module_found": mod_spec is not None,
        "cli_binary_path": cli_path,
        "status": "available_local" if available else "unavailable",
        "reason": (
            "Installed locally (manual model/checkpoint verification still required before use)."
            if available
            else f"{meta['name']} is not installed locally. Install manually only if opted in; see {meta['official_url']}."
        ),
        "auto_install_attempted": False,
        "auto_download_attempted": False,
    }


def probe_all_enhancers() -> Dict[str, Dict[str, object]]:
    return {name: check_enhancer_availability(name) for name in EXTERNAL_ENHANCERS}


def _gentle_dc_and_highpass(wav: np.ndarray, sr: int, cutoff_hz: float = 60.0) -> np.ndarray:
    """First-order gentle DC removal + sub-bass rumble high-pass (pure numpy, preserves voice/breaths)."""
    x = np.asarray(wav, dtype=np.float64)
    if len(x) < 4:
        return x.astype(np.float32)
    x = x - float(np.mean(x))
    # One-pole RC high-pass filter: y[n] = alpha * (y[n-1] + x[n] - x[n-1])
    rc = 1.0 / (2.0 * math.pi * float(cutoff_hz))
    dt = 1.0 / float(sr)
    alpha = rc / (rc + dt)
    # Vectorized via scipy lfilter if present, else clean FFT gentle rolloff (zero-phase, no edge ringing)
    try:
        from scipy.signal import lfilter  # type: ignore

        y = lfilter([alpha, -alpha], [1.0, -alpha], x)
        return np.clip(y, -1.0, 1.0).astype(np.float32)
    except Exception:
        freqs = np.fft.rfftfreq(len(x), d=dt)
        spec = np.fft.rfft(x)
        # Smooth 2nd-order magnitude transfer |H(f)| = f^2 / (f^2 + fc^2)
        f2 = freqs ** 2
        gain = f2 / (f2 + float(cutoff_hz) ** 2)
        gain[0] = 0.0
        y = np.fft.irfft(spec * gain, n=len(x))
        return np.clip(y, -1.0, 1.0).astype(np.float32)


def apply_source_cleaning(
    wav: np.ndarray,
    sr: int,
    policy: SourceCleaningPolicy,
    *,
    conservative_gain_db: float = 0.0,
    strict_external: bool = False,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Apply per-source optional processing safely. Never fakes external enhancer results."""
    policy.validate()
    x = np.asarray(wav, dtype=np.float32)
    if policy.exclude:
        raise ValueError(f"Source {policy.source!r} is excluded: {policy.exclude_reason}")

    if policy.mode == "none":
        gain = max(-12.0, min(float(policy.max_gain_db), float(conservative_gain_db)))
        y = np.clip(x * (10.0 ** (gain / 20.0)), -1.0, 1.0).astype(np.float32) if gain != 0.0 else x.copy()
        return y, {
            "mode": "none",
            "applied_gain_db": round(gain, 3),
            "audio_denoised": False,
            "external_tool_used": None,
            "breaths_and_endings_preserved": True,
        }

    if policy.mode == "gentle_gain_only":
        gain = max(-12.0, min(float(policy.max_gain_db), float(conservative_gain_db)))
        y = np.clip(x * (10.0 ** (gain / 20.0)), -1.0, 1.0).astype(np.float32)
        return y, {
            "mode": "gentle_gain_only",
            "applied_gain_db": round(gain, 3),
            "audio_denoised": False,
            "external_tool_used": None,
            "breaths_and_endings_preserved": True,
        }

    if policy.mode == "gentle_highpass":
        y = _gentle_dc_and_highpass(x, sr, cutoff_hz=policy.highpass_hz)
        gain = max(-12.0, min(float(policy.max_gain_db), float(conservative_gain_db)))
        if gain != 0.0:
            y = np.clip(y * (10.0 ** (gain / 20.0)), -1.0, 1.0).astype(np.float32)
        return y, {
            "mode": "gentle_highpass",
            "highpass_hz": float(policy.highpass_hz),
            "applied_gain_db": round(gain, 3),
            "audio_denoised": False,
            "external_tool_used": None,
            "breaths_and_endings_preserved": True,
        }

    # Optional external enhancer hook (never auto-install, never fake denoised output)
    tool_key = policy.mode.replace("external_", "")
    probe = check_enhancer_availability(tool_key)
    if not probe["available"]:
        if strict_external:
            raise RuntimeError(
                f"Requested external enhancer {probe['name']} for source {policy.source!r} is unavailable. "
                f"Official repo: {probe['official_url']}"
            )
        return x.copy(), {
            "mode": policy.mode,
            "status": "unavailable",
            "available": False,
            "official_url": probe["official_url"],
            "reason": probe["reason"],
            "audio_modified": False,
            "audio_denoised": False,
            "external_tool_used": None,
        }

    # Even if installed locally, explicit external model weights & offline execution are user-controlled
    return x.copy(), {
        "mode": policy.mode,
        "status": "hook_ready_manual_execution_required",
        "available": True,
        "official_url": probe["official_url"],
        "reason": "External tool detected locally; run offline enhancement step explicitly with verified local weights rather than auto-downloading inside ingest.",
        "audio_modified": False,
        "audio_denoised": False,
        "external_tool_used": tool_key,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect optional external audio enhancers or validate per-source cleaning config.")
    ap.add_argument("--probe", action="store_true", help="Report local availability and official URLs of optional enhancers.")
    ap.add_argument("--validate-config", type=Path, help="Validate a per-source cleaning config JSON file.")
    args = ap.parse_args()

    out: Dict[str, object] = {}
    if args.probe or not args.validate_config:
        out["enhancers"] = probe_all_enhancers()
    if args.validate_config:
        bundle = load_cleaning_config(args.validate_config)
        out["validated_config"] = bundle.to_dict()
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
