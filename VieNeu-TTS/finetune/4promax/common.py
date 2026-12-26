"""Paths and review contracts shared by the isolated 4Promax pipeline."""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROJECT = REPO.parent
HOME = PROJECT / "4promax"
DATA_VERSION = os.environ.get("VIENEU_4PROMAX_DATA_VERSION", "")
if DATA_VERSION and not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", DATA_VERSION):
    raise ValueError("Invalid 4Promax dataset version")
DATA = HOME / "data_versions" / DATA_VERSION if DATA_VERSION else HOME / "data"
BASE = "pnnbao-ump/VieNeu-TTS-v3-Turbo"
BASE_REVISION = "61b85e3d937fbbacb387714180e8182823512523"
PINNED_BASE = PROJECT / "hf_cache/hub/models--pnnbao-ump--VieNeu-TTS-v3-Turbo/snapshots" / BASE_REVISION
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "finetune"))
os.environ.setdefault("HF_HOME", str(PROJECT / "hf_cache"))
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def base_path():
    if not (PINNED_BASE/"update/model.safetensors").is_file():
        raise ValueError("Pinned official base is not cached: " + str(PINNED_BASE))
    return str(PINNED_BASE)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def fingerprint(row):
    fields = {k: row.get(k) for k in ("file_name", "text", "source", "start", "end", "audio_sha256", "audio_path")}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def reviewed(row, decision):
    return bool(decision and decision.get("fingerprint") == fingerprint(row)
                and decision.get("decision") == "approve"
                and all(decision.get(k) is True for k in
                        ("transcript_ok", "speaker_ok", "audio_ok", "boundary_ok"))
                and decision.get("reviewer", "").strip()
                and decision.get("note", "").strip()
                and decision.get("corrected_text", "").strip()
                and not row.get("hard_errors"))


def machine_screened(row, decision):
    return bool(decision and decision.get("fingerprint") == fingerprint(row)
                and decision.get("review_mode") == "automatic_approximate"
                and decision.get("decision") == "machine_accept"
                and decision.get("human_clip_review") is False
                and decision.get("speaker_source_confirmed_by_user") is True
                and decision.get("asr_agreement_passed") is True
                and decision.get("audio_screen_passed") is True
                and decision.get("boundary_screen_passed") is True
                and decision.get("corrected_text", "").strip()
                and not row.get("hard_errors"))


def audio_path(row):
    path = Path(row.get("audio_path") or PROJECT / "dataset/raw_audio" / row["file_name"]).resolve()
    if path.parent not in ((PROJECT/"dataset/raw_audio").resolve(), (DATA/"raw_audio").resolve()):
        raise ValueError("Audio path outside approved directories")
    return path


def read_metadata(path):
    """Two-column legacy format: preserve every pipe after the first delimiter."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.startswith("file_name|"):
            continue
        name, sep, text = line.partition("|")
        if not sep or not name.strip() or not text.strip():
            raise ValueError("Invalid metadata row")
        rows.append({"file_name": name.strip(), "text": text.strip()})
    return rows

def recording_paths():
    manifest = DATA / "recordings.json"
    if manifest.exists():
        return {k: Path(v) for k, v in json.loads(manifest.read_text("utf-8")).items()}
    return {name: PROJECT/"raw"/name for name in
            ("3tieng13p_vocals.flac", "5tieng27p_vocals.flac")}
