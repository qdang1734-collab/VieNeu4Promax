"""Explicit private backups. Never copy raw audio on a checkpoint-only request."""
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from common import digest, write_json


def inventory(root):
    result = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Refusing linked dataset entries")
        if path.is_file():
            result[path.relative_to(root).as_posix()] = digest(path)
    return result


def save_snapshot(source, folder):
    source, folder = Path(source).resolve(), Path(folder).resolve()
    if not (source / "queue.json").is_file() or folder.is_relative_to(source):
        raise ValueError("Missing review queue or nested destination")
    folder.mkdir(parents=True, exist_ok=True)
    name = uuid.uuid4().hex
    dest = folder / name
    expected = inventory(source)
    shutil.copytree(source, dest, symlinks=True)
    if inventory(dest) != expected:
        raise ValueError("Backup verification failed")
    write_json(folder / "latest.json", dict(name=name, original=str(source), files=expected))


def restore_snapshot(folder, target):
    folder, target = Path(folder).resolve(), Path(target).resolve()
    record = json.loads((folder / "latest.json").read_text(encoding="utf8"))
    src = (folder / record["name"]).resolve()
    if src.parent != folder or str(target) != record["original"]:
        raise ValueError("Restore to the original project path")
    if target.exists() and any(target.iterdir()):
        raise FileExistsError("Restore before ingest or diagnosis. Destination is not empty")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "dataset"
        shutil.copytree(src, stage, symlinks=True)
        if inventory(stage) != record["files"]:
            raise ValueError("Snapshot corrupted")
        if target.exists():
            target.rmdir()
        os.rename(stage, target)
