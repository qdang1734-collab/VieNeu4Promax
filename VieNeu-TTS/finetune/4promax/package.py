"""Merge only a completed supervised run's validation-selected trained adapter."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from common import BASE, DATA, HOME, PROJECT, REPO, audio_path, base_path, digest, write_json
from conditioning import load_anchor
from train import verified_release
from vieneu_lora.utils import resolve_precision


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--precision", choices=["auto", "fp16", "bf16", "fp32"], default="auto",
                    help="Export precision forwarded to merge_lora.py (auto selects T4-safe fp16 or native bf16)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--pronunciation-dict", default=None)
    args = ap.parse_args()
    release = verified_release(args.pronunciation_dict)
    run = (HOME / "runs" / args.run).resolve()
    if run.parent != (HOME / "runs").resolve():
        raise ValueError("Invalid run")
    if not (run / "complete.json").exists():
        raise ValueError("Training has not completed")
    best = json.loads((run / "best.json").read_text(encoding="utf-8"))
    if best["release_sha256"] != digest(DATA / "release.json"):
        raise ValueError("Selected adapter belongs to a different reviewed dataset release")
    if best["step"] <= 0:
        raise ValueError("No trained adapter beats base validation loss; do not publish step-zero adapter")

    precision_spec = resolve_precision(args.precision, args.device)
    output = run / "merged"
    state_path = run / "merge_state.json"
    identity = {
        "release_sha256": best["release_sha256"],
        "best_step": best["step"],
        "adapter_sha256": digest(run / "best_adapter/adapter_model.safetensors"),
    }
    if output.exists():
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        if not state.get("merge_complete") or any(state.get(k) != v for k, v in identity.items()):
            raise ValueError("Refusing to overwrite an incomplete or unrelated merged model")
        if digest(output / "update/model.safetensors") != state["model_sha256"]:
            raise ValueError("Merged model changed after packaging")
    else:
        subprocess.run(
            [
                sys.executable,
                str(REPO / "finetune/merge_lora.py"),
                "--adapter", str(run / "best_adapter"),
                "--out", str(output),
                "--base", base_path(),
                "--precision", precision_spec.mode,
                "--device", precision_spec.device_type,
            ],
            check=True,
            cwd=PROJECT,
        )
        write_json(
            state_path,
            {
                **identity,
                "merge_complete": True,
                "precision": precision_spec.mode,
                "model_sha256": digest(output / "update/model.safetensors"),
            },
        )
    manifest = json.loads((DATA / "approved_manifest.json").read_text(encoding="utf-8"))
    candidates = [r for r in manifest if r["split"] == "train" and 3 <= r["duration"] <= 8]
    if not candidates:
        raise ValueError("No approved 3-8s training enrollment clip")
    ref = max(candidates, key=lambda r: r.get("speaker_similarity") or 0.0)
    import numpy as np
    import soundfile as sf
    from vieneu import Vieneu
    speaker = load_anchor(release)
    if speaker is None:
        tts = Vieneu(
            mode="v3turbo",
            backend="onnx",
            precision="fp32",
            backbone_repo=base_path(),
            onnx_dir=str(Path(base_path()) / "onnx_update"),
        )
        wav, sr = sf.read(audio_path(ref), dtype="float32", always_2d=True)
        speaker = np.asarray(tts.engine._ensure_speaker_encoder().embed(wav.mean(axis=1), sr))
        del tts
    if speaker.shape != (192,) or not np.isfinite(speaker).all():
        raise ValueError("Invalid enrollment embedding")
    write_json(
        output / "voices_v3_turbo.json",
        {
            "default_voice": "VieNeu4Promax",
            "presets": {
                "VieNeu4Promax": {
                    "description": "Supervised single-speaker 4Promax",
                    "gender": "",
                    "speaker_emb": [round(float(x), 6) for x in speaker],
                    "codes": None,
                }
            },
        },
    )
    write_json(
        run / "package.json",
        {
            "model": str(output),
            "best": best,
            "precision": precision_spec.mode,
            "enrollment": ref["file_name"],
            "supervised": True,
            "inference_verified": False,
            "review_mode": release.get("review_mode"),
            "data_version": release.get("data_version"),
            "conditioning": release.get("conditioning", "per_clip_speaker_embedding"),
        },
    )
    # This checks real model loading and WAV generation. It does not claim human
    # acceptance, speaker similarity or prosody improvement.
    subprocess.run(
        [
            sys.executable,
            str(REPO / "finetune/4promax/inference.py"),
            "--model", str(output),
            "--text", "Tôi đã trở về nhà. Bạn nghe rõ câu cuối này chưa?",
            "--seed", "42",
            "--device", precision_spec.device_type,
            "--dtype", precision_spec.mode,
            *(["--pronunciation-dict", args.pronunciation_dict] if args.pronunciation_dict else []),
        ],
        check=True,
    )
    package = json.loads((run / "package.json").read_text(encoding="utf-8"))
    write_json(run / "package.json", {**package, "inference_verified": True})
    previous = HOME / "active_model.json"
    if previous.exists():
        record = json.loads(previous.read_text(encoding="utf-8"))
        write_json(HOME / "active_models" / (Path(record["model"]).parent.name + ".json"), record)
    active = {
        "model": str(output),
        "run": args.run,
        "precision": precision_spec.mode,
        "supervised": True,
        "inference_smoke_passed": True,
        "human_ab_passed": False,
        "review_mode": release.get("review_mode"),
        "data_version": release.get("data_version"),
        "conditioning": release.get("conditioning", "per_clip_speaker_embedding"),
    }
    write_json(run / "active_model_record.json", active)
    write_json(HOME / "active_model.json", active)


if __name__ == "__main__":
    main()
