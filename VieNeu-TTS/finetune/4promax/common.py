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
DEFAULT_PRONUNCIATION_DICT = REPO / "finetune/4promax/pronunciation_dict.json"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "finetune"))
os.environ.setdefault("HF_HOME", str(PROJECT / "hf_cache"))
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_json(value) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize_text_key(text: str) -> str:
    """Canonical text normalization key for cross-source duplicate detection."""
    return re.sub(r"[\W_]+", "", str(text or "").casefold())


def base_path():
    if not (PINNED_BASE / "update/model.safetensors").is_file():
        raise ValueError("Pinned official base is not cached: " + str(PINNED_BASE))
    return str(PINNED_BASE)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def pronunciation_dict_info(path=None):
    """Return active pronunciation dictionary metadata and SHA-256 fingerprint.

    Delegates to ``text_pipeline.pronunciation_dict_info`` when available so
    prepare/train/inference share the exact same resolution and fingerprint.
    """
    try:
        import text_pipeline  # type: ignore

        fn = getattr(text_pipeline, "pronunciation_dict_info", None)
    except ImportError:
        fn = None

    if callable(fn):
        info = dict(fn(path=path))
        fp = info.get("fingerprint") or info.get("pronunciation_dict_fingerprint")
        ver = info.get("version") or info.get("pronunciation_dict_version")
        info["fingerprint"] = fp
        info["pronunciation_dict_fingerprint"] = fp
        info["version"] = ver
        info["pronunciation_dict_version"] = ver
        return info

    candidate = path or os.getenv("V4_PRONUNCIATION")
    resolved = Path(candidate) if candidate else (DEFAULT_PRONUNCIATION_DICT if DEFAULT_PRONUNCIATION_DICT.is_file() else None)
    if resolved is None:
        return {
            "path": None,
            "fingerprint": None,
            "pronunciation_dict_fingerprint": None,
            "version": None,
            "pronunciation_dict_version": None,
        }
    resolved = resolved.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Pronunciation dictionary not found: {resolved}")
    raw = json.loads(resolved.read_text(encoding="utf-8-sig"))
    fp = digest(resolved)
    ver = str(raw.get("version")) if isinstance(raw, dict) and raw.get("version") is not None else None
    return {
        "path": str(resolved),
        "fingerprint": fp,
        "pronunciation_dict_fingerprint": fp,
        "version": ver,
        "pronunciation_dict_version": ver,
    }


def compute_dataset_fingerprint(release: dict) -> str:
    """Compute a deterministic SHA-256 fingerprint for a built dataset release manifest."""
    canonical = {
        "files": release.get("files") or {},
        "counts": release.get("counts") or {},
        "base_revision": release.get("base_revision"),
        "text_pipeline_sha256": release.get("text_pipeline_sha256"),
        "pronunciation_dict_fingerprint": release.get("pronunciation_dict_fingerprint"),
        "queue_sha256": release.get("queue_sha256"),
        "decisions_sha256": release.get("decisions_sha256"),
        "review_mode": release.get("review_mode"),
        "data_version": release.get("data_version", ""),
    }
    return digest_json(canonical)


def fingerprint(row):
    fields = {k: row.get(k) for k in ("file_name", "text", "source", "start", "end", "audio_sha256", "audio_path")}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def reviewed(row, decision):
    return bool(
        decision
        and decision.get("fingerprint") == fingerprint(row)
        and decision.get("decision") == "approve"
        and all(
            decision.get(k) is True
            for k in ("transcript_ok", "speaker_ok", "audio_ok", "boundary_ok")
        )
        and decision.get("reviewer", "").strip()
        and decision.get("note", "").strip()
        and decision.get("corrected_text", "").strip()
        and not row.get("hard_errors")
    )


def machine_screened(row, decision):
    return bool(
        decision
        and decision.get("fingerprint") == fingerprint(row)
        and decision.get("review_mode") == "automatic_approximate"
        and decision.get("decision") == "machine_accept"
        and decision.get("human_clip_review") is False
        and decision.get("speaker_source_confirmed_by_user") is True
        and decision.get("asr_agreement_passed") is True
        and decision.get("audio_screen_passed") is True
        and decision.get("boundary_screen_passed") is True
        and decision.get("corrected_text", "").strip()
        and not row.get("hard_errors")
    )


def audio_path(row, data_dir=None):
    base_data = Path(data_dir) if data_dir is not None else DATA
    path = Path(row.get("audio_path") or PROJECT / "dataset/raw_audio" / row["file_name"]).resolve()
    allowed = {(PROJECT / "dataset/raw_audio").resolve(), (base_data / "raw_audio").resolve()}
    if path.parent not in allowed:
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


def recording_paths(data_dir=None):
    base_data = Path(data_dir) if data_dir is not None else DATA
    manifest = base_data / "recordings.json"
    if manifest.exists():
        raw = json.loads(manifest.read_text("utf-8"))
        paths = {}
        for k, v in raw.items():
            if isinstance(v, dict):
                if v.get("excluded"):
                    continue
                paths[k] = Path(v["path"])
            else:
                paths[k] = Path(v)
        return paths
    return {
        name: PROJECT / "raw" / name
        for name in ("3tieng13p_vocals.flac", "5tieng27p_vocals.flac")
    }
