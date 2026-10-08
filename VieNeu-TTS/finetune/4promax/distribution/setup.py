"""Install the isolated release environment, verify assets, then launch locally."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import venv

ROOT = Path(__file__).resolve().parent


def restore_assets(root=ROOT):
    manifest = json.loads((root / "release.json").read_text(encoding="utf-8"))
    pointers = []
    for name in manifest["files"]:
        path = root / name
        if path.is_file() and path.stat().st_size < 1024:
            with path.open("rb") as stream:
                if stream.read(42).startswith(b"version https://git-lfs.github.com/spec/v1"):
                    pointers.append(name)
    if pointers:
        try:
            subprocess.run(["git", "lfs", "pull"], cwd=root, check=True)
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            raise SystemExit("Model files are Git LFS pointers. Install Git LFS and authenticate to this private repo, then run setup again.") from exc
    missing = [name for name in manifest["files"] if not (root / name).is_file()]
    if not missing:
        return
    descriptor = root / "release-download.json"
    if not descriptor.exists():
        raise SystemExit("Model assets missing. Use git clone with Git LFS or download the complete release archive.")
    download = json.loads(descriptor.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / download["asset"]
        if download["private"]:
            try:
                subprocess.run(["gh", "release", "download", download["tag"], "--repo", download["repo"],
                                "--pattern", download["asset"], "--dir", temp], check=True)
            except (FileNotFoundError, subprocess.CalledProcessError) as exc:
                raise SystemExit("Private repo: download the release archive in your browser, or install gh and run gh auth login first.") from exc
        else:
            url = "https://github.com/" + download["repo"] + "/releases/download/" + download["tag"] + "/" + download["asset"]
            with urllib.request.urlopen(url, timeout=60) as response, archive.open("wb") as output:
                while block := response.read(1024 * 1024):
                    output.write(block)
        h = hashlib.sha256()
        with archive.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != download["sha256"]:
            raise ValueError("Downloaded archive checksum mismatch")
        # Never extract arbitrary paths, symlinks or files over existing source code.
        with tarfile.open(archive, "r:gz") as tar:
            for name in missing:
                path = (root / name).resolve()
                if not path.is_relative_to(root.resolve()):
                    raise ValueError("Unsafe asset path")
                member = tar.getmember("VieNeu4Promax/" + name)
                if not member.isfile():
                    raise ValueError("Asset must be a regular file")
                stream = tar.extractfile(member)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as output:
                    while block := stream.read(1024 * 1024):
                        output.write(block)


def verify(root=ROOT):
    manifest = json.loads((root / "release.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError("Missing or unsafe release file: " + name)
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != expected:
            raise ValueError("Release checksum mismatch: " + name)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--install-only", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Port must be between 1024 and 65535")
    if not args.check:
        restore_assets()
    manifest = verify()
    print("Release verified:", manifest["run"], flush=True)
    if args.check:
        return
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Please install Python 3.12, then run: python setup.py")
    if sys.platform not in ("linux", "win32"):
        raise SystemExit("This release supports Linux/Windows with an NVIDIA CUDA GPU only.")
    env = ROOT / ".venv"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        venv.EnvBuilder(with_pip=True).create(env)
    requirements = ROOT / "requirements.txt"
    identity = hashlib.sha256(requirements.read_bytes()).hexdigest()
    marker = env / "4promax-installed.json"
    installed = json.loads(marker.read_text()) if marker.exists() else {}
    if installed.get("requirements_sha256") != identity:
        subprocess.run([str(python), "-m", "pip", "install", "--upgrade", "pip"], check=True)
        subprocess.run([str(python), "-m", "pip", "install", "torch==2.11.0", "--index-url",
                        "https://download.pytorch.org/whl/cu128"], check=True)
        subprocess.run([str(python), "-m", "pip", "install", "-r", str(requirements)], check=True)
        marker.write_text(json.dumps({"requirements_sha256": identity}), encoding="utf-8")
    subprocess.run([str(python), "-c", "import torch; assert torch.cuda.is_available(), 'NVIDIA CUDA GPU/driver required'; print(torch.cuda.get_device_name(0))"], check=True)
    if not args.install_only:
        subprocess.run([str(python), str(ROOT / "app.py"), "--port", str(args.port)], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
