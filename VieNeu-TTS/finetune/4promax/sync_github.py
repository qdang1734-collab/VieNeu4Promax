"""Synchronize reviewed source changes to the user's separate private checkout."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

from common import HOME, REPO, digest, write_json

CHECKOUT = HOME / "github/VieNeu4Promax"
REMOTE = "git@github.com:qdang1734-collab/VieNeu4Promax.git"
TEMPLATES = ("setup.py", "app.py", "README.md", "requirements.txt", ".gitignore", ".gitattributes",
             "TOM_TAT_VIENEU4PROMAX.txt")


def git(*args, capture=False):
    result = subprocess.run(["git", "-C", str(CHECKOUT), *args], check=True,
                            capture_output=capture, text=True)
    return result.stdout.strip() if capture else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--message", required=True)
    ap.add_argument("--publish-model", action="store_true")
    args = ap.parse_args()
    if git("remote", "get-url", "origin", capture=True) != REMOTE:
        raise ValueError("Wrong publication remote")
    if git("status", "--porcelain", capture=True):
        raise ValueError("Publication checkout is dirty; inspect and preserve its changes first")
    git("fetch", "origin", "main")
    if git("rev-parse", "HEAD", capture=True) != git("rev-parse", "origin/main", capture=True):
        raise ValueError("Publication branch differs from remote; reconcile without force-push")
    manifest = json.loads((CHECKOUT / "release.json").read_text())
    # Asset identity stays frozen. Updating the model is a separate release operation.
    for name, expected in manifest["files"].items():
        if digest(CHECKOUT / name) != expected:
            raise ValueError("Publication release changed unexpectedly: " + name)
    paths = []
    for tree in ("src", "finetune"):
        for source in sorted((REPO / tree).rglob("*")):
            relative = source.relative_to(REPO)
            if (not source.is_file() or "__pycache__" in relative.parts
                    or source.suffix == ".pyc" or ".bak" in source.name):
                continue
            paths.append((source, CHECKOUT / "VieNeu-TTS" / relative))
    for name in TEMPLATES:
        paths.append((REPO / "finetune/4promax/distribution" / name, CHECKOUT / name))
    secret = re.compile(rb"BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY|github_pat_[A-Za-z0-9_]+|gh[pousr]_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{30,}")
    for source, target in paths:
        if secret.search(source.read_bytes()):
            raise ValueError("Possible secret in source; do not publish: " + str(source))
    for source, target in paths:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        manifest["files"][target.relative_to(CHECKOUT).as_posix()] = digest(target)
    model_paths = []
    if args.publish_model:
        active = json.loads((HOME / "active_model.json").read_text())
        model = Path(active["model"]).resolve()
        if model.parent.parent != (HOME / "runs").resolve() or model.name != "merged":
            raise ValueError("Invalid active model location")
        package = json.loads((model.parent / "package.json").read_text())
        merged = json.loads((model.parent / "merge_state.json").read_text())
        if not ((model.parent / "complete.json").is_file() and active.get("supervised")
                and active.get("inference_smoke_passed") and package.get("inference_verified")
                and package["best"]["step"] > 0):
            raise ValueError("Do not publish an incomplete or unverified model")
        if digest(model / "update/model.safetensors") != merged["model_sha256"]:
            raise ValueError("Model differs from verified merged weights")
        relative = Path("4promax/runs") / active["run"] / "merged"
        target = CHECKOUT / relative
        for source in sorted(model.rglob("*")):
            if source.is_file():
                output = target / source.relative_to(model)
                if output.exists() and digest(output) != digest(source):
                    raise ValueError("Never overwrite a published model run")
                output.parent.mkdir(parents=True, exist_ok=True)
                if not output.exists():
                    shutil.copy2(source, output)
                manifest["files"][output.relative_to(CHECKOUT).as_posix()] = digest(output)
        provenance = target.parent / "package.json"
        if not provenance.exists():
            write_json(provenance, {"supervised": True, "inference_verified": True,
                "review_mode": active["review_mode"], "data_version": active["data_version"],
                "best_step": package["best"]["step"]})
        manifest["files"][provenance.relative_to(CHECKOUT).as_posix()] = digest(provenance)
        manifest.update({"model": relative.as_posix(), "run": active["run"],
                         "review_mode": active["review_mode"],
                         "human_ab_passed": active.get("human_ab_passed", False)})
        model_paths = [str(relative.parent)]
    write_json(CHECKOUT / "release.json", manifest)
    git("add", "VieNeu-TTS/src", "VieNeu-TTS/finetune", "release.json", *TEMPLATES, *model_paths)
    changed = subprocess.run(["git", "-C", str(CHECKOUT), "diff", "--cached", "--quiet"])
    if changed.returncode == 1:
        git("commit", "-m", args.message)
    elif changed.returncode != 0:
        raise ValueError("Cannot inspect staged changes")
    git("push", "origin", "main")


if __name__ == "__main__":
    main()
