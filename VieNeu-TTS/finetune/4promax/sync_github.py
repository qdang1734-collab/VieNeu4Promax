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
TEMPLATES = ("setup.py", "app.py", "README.md", "requirements.txt", ".gitignore", ".gitattributes")


def git(*args, capture=False):
    result = subprocess.run(["git", "-C", str(CHECKOUT), *args], check=True,
                            capture_output=capture, text=True)
    return result.stdout.strip() if capture else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--message", required=True)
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
            if (not source.is_file() or any(p in ("__pycache__", "distribution") for p in relative.parts)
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
    write_json(CHECKOUT / "release.json", manifest)
    git("add", "VieNeu-TTS/src", "VieNeu-TTS/finetune", "release.json", *TEMPLATES)
    changed = subprocess.run(["git", "-C", str(CHECKOUT), "diff", "--cached", "--quiet"])
    if changed.returncode == 1:
        git("commit", "-m", args.message)
    elif changed.returncode != 0:
        raise ValueError("Cannot inspect staged changes")
    git("push", "origin", "main")


if __name__ == "__main__":
    main()
