"""Create a fresh allowlisted source tree and self-contained release archive."""
import argparse
import json
from pathlib import Path
import shutil
import tarfile

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import HOME, PROJECT, REPO, digest, write_json

CODEC_REVISION = "6aa02b01e445cc585582cf0ba480bc3ea6c8dd68"


def export(destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError("Use a fresh export directory; never overwrite an existing checkout")
    active = json.loads((HOME / "active_model.json").read_text())
    model = Path(active["model"]).resolve()
    if model.parent.parent != (HOME / "runs").resolve() or model.name != "merged":
        raise ValueError("Active model must be a separate 4Promax run")
    package = json.loads((model.parent / "package.json").read_text())
    merge = json.loads((model.parent / "merge_state.json").read_text())
    if not (active.get("supervised") and active.get("inference_smoke_passed")
            and package.get("inference_verified") and package["best"]["step"] > 0):
        raise ValueError("Only completed, inference-verified supervised models can be exported")
    if digest(model / "update/model.safetensors") != merge["model_sha256"]:
        raise ValueError("Model differs from verified merged checkpoint")
    destination.mkdir(parents=True)
    templates = Path(__file__).resolve().parent
    for name in ("setup.py", "app.py", "requirements.txt", "README.md", ".gitignore", ".gitattributes",
                 "TOM_TAT_VIENEU4PROMAX.txt"):
        shutil.copy2(templates / name, destination / name)
    out_repo = destination / "VieNeu-TTS"
    out_repo.mkdir()
    for name in ("src", "finetune"):
        shutil.copytree(REPO / name, out_repo / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.bak*"))
    shutil.copy2(REPO / "LICENSE", out_repo / "LICENSE")
    (destination / "NOTICE").write_text("VieNeu-TTS: https://github.com/pnnbao97/VieNeu-TTS\n"
        "Source snapshot includes local 4Promax changes. Apache-2.0; original authors retain copyright.\n"
        "MOSS codec: OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano, revision " + CODEC_REVISION + "\n"
        "Codec Python sources retain their upstream Apache-2.0 notices.\n", encoding="utf-8")
    relative_model = Path("4promax/runs") / active["run"] / "merged"
    shutil.copytree(model, destination / relative_model)
    # Inference needs supervised provenance, not training transcripts or enrollment filenames.
    write_json(destination / relative_model.parent / "package.json", {
        "supervised": True, "inference_verified": True, "review_mode": active["review_mode"],
        "data_version": active["data_version"], "best_step": package["best"]["step"]})
    codec = PROJECT / "hf_cache/hub/models--OpenMOSS-Team--MOSS-Audio-Tokenizer-Nano/snapshots" / CODEC_REVISION
    shutil.copytree(codec, destination / "assets/codec", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    files = {str(p.relative_to(destination)).replace("\\", "/"): digest(p)
             for p in sorted(destination.rglob("*")) if p.is_file()}
    write_json(destination / "release.json", {"run": active["run"], "model": relative_model.as_posix(),
        "supervised": True, "human_ab_passed": active.get("human_ab_passed", False),
        "review_mode": active["review_mode"], "base_revision": "61b85e3d937fbbacb387714180e8182823512523",
        "codec_revision": CODEC_REVISION, "files": files})
    archive = destination.parent / ("VieNeu4Promax-" + active["run"] + ".tar.gz")
    if archive.exists():
        raise ValueError("Refusing to overwrite an existing release archive")
    def release_only(member):
        parts = Path(member.name).parts[1:]
        if any(part in (".git", ".venv", "__pycache__", ".credentials", "evaluation", "requests") for part in parts):
            return None
        return member

    with tarfile.open(archive, "w:gz") as tar:
        tar.add(destination, arcname="VieNeu4Promax", filter=release_only)
    print(json.dumps({"source": str(destination), "archive": str(archive),
                      "archive_sha256": digest(archive), "run": active["run"]}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--destination", required=True)
    export(ap.parse_args().destination)
