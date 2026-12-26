"""Shared 4-stage supervised/inference text & pronunciation pipeline.

Stages:
  1. display_text    : original script/subtitle text (NEVER mutated)
  2. spoken_text     : word-bounded, longest-match-first pronunciation rewrites
                       (only human-approved rules apply by default; unapproved
                       candidates remain untouched and flagged for listening)
  3. normalized_text : SEA-G2P normalization stage (preserves punctuation when
                       punc_norm=False and preserves inline nonverbal cues)
  4. phonemes        : SEA-G2P phonemization (``phones_for_text``)

Used identically during dataset preparation (prepare.py) and inference
(inference.py), bound by the external dictionary SHA-256 fingerprint.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger("4promax.text_pipeline")

DEFAULT_PRONUNCIATION_DICT = Path(__file__).resolve().with_name("pronunciation_dict.json")

# Inline bracket/angle cues (e.g. [cười], [Al], <|emotion_1|>, <en>) are kept
# intact and never rewritten by pronunciation rules.
_INLINE_TAG_SPLIT_RE = re.compile(r"(\[[^]]*\]|<[^>]*>)")

# Critical safety guards from Gop_y_V4.txt:
# - NEVER turn "Al" into "AI", "ây ai", or "An".
# - NEVER blindly rewrite all "r" into "gi".
FORBIDDEN_REWRITES: Dict[str, frozenset[str]] = {
    "al": frozenset({"ai", "a i", "ây ai", "ây-ai", "an"}),
}

_BLIND_R_TARGETS = frozenset({"gi", "d", "z"})

# Conservative English-in-Vietnamese vocabulary (for prosody tagging when a term
# is not explicitly listed in pronunciation_dict.json).
_KNOWN_ENGLISH_WORDS = frozenset(
    "light novel anime wiki series episode season chapter arc spoiler review "
    "update video audio podcast channel stream clip mic studio voice model prompt "
    "token dataset batch checkpoint colab github online offline server client script "
    "demo beta alpha pro max plus ultra mini nano turbo fan game boss skill level "
    "rank buff nerf team solo combo ending opening theme soundtrack bgm ost main sub "
    "dub canon filler isekai fantasy magic knight sword king queen lord hero villain "
    "world zero part volume book story plot twist scene flashback monologue dialogue "
    "narrator character design art style tone pitch pause chunk speed rate gain noise "
    "filter clean raw mix master track file link drive cloud backup resume export "
    "import test check ok okay sorry thanks hello bye yes no wait stop start next "
    "workflow pipeline training inference speaker dataset".split()
)
_FOREIGN_ONLY_LETTERS = frozenset("fjwzFJWZ")
_ENGLISH_SUFFIX_OR_CLUSTER_RE = re.compile(
    r"(?:tion|sion|ment|ness|able|ible|ing|ies|sh|wh|wr|kn|ck|pr|br|cr|dr|fr|gr|"
    r"pl|bl|cl|fl|gl|sl|sm|sn|sp|st|sw|sk|sc|ll|ss|tt|pp|dd|ff|zz|[bdfklrsvxz]$)",
    re.IGNORECASE,
)
_VI_COMMON_UNACCENTED = frozenset(
    "anh em con cho khi sau hay trong ra vo do no ta la tu co di an ai oi "
    "ban nam ba bon tam chin muoi tram nghin nguoi nha xem nghe noi len xuong "
    "qua lai het cung chua roi thi ma va vi nen de neu tuy song con hoac "
    "khong moi mot hai sau bay muoi van dang se da duoc biet lam noi nhu".split()
)


def _norm_key(text: str) -> str:
    return " ".join(str(text).strip().casefold().split())


def _check_forbidden_rewrite(
    term: str,
    spoken: str,
    extra_forbidden: Optional[Mapping[str, Sequence[str]]] = None,
) -> None:
    term_norm = _norm_key(term)
    spoken_norm = _norm_key(spoken)
    if term_norm == "r" and spoken_norm in _BLIND_R_TARGETS:
        raise ValueError(
            f"Forbidden pronunciation rule {term!r} -> {spoken!r}: "
            "never blindly turn 'r' into 'gi'/'d'."
        )
    banned = set(FORBIDDEN_REWRITES.get(term_norm, ()))
    if extra_forbidden:
        for k, vals in extra_forbidden.items():
            if _norm_key(k) == term_norm:
                banned.update(_norm_key(v) for v in vals)
    if spoken_norm in banned:
        raise ValueError(
            f"Forbidden pronunciation rewrite {term!r} -> {spoken!r}: "
            "NEVER turn 'Al' into 'AI', 'ây ai', or 'An'."
        )


def _term_pattern(term: str, case_sensitive: bool) -> str:
    escaped = re.escape(term)
    body = escaped if case_sensitive else f"(?i:{escaped})"
    left = r"(?<!\w)" if term[0].isalnum() or term[0] == "_" else r"(?<!\S)"
    right = r"(?!\w)" if term[-1].isalnum() or term[-1] == "_" else r"(?!\S)"
    return f"{left}(?:{body}){right}"


def validate_pronunciation_dict(data: Any) -> Dict[str, Any]:
    """Validate either structured v2 dict JSON or legacy flat ``{term: spoken}`` JSON.

    Returns a normalized internal representation with:
      - ``schema_version`` (1 for legacy flat, 2 for structured)
      - ``version`` (str)
      - ``legacy_flat_format`` (bool)
      - ``policy`` (dict)
      - ``entries`` (list of normalized entry dicts, sorted longest-match-first)
    """
    if not isinstance(data, dict) or not data:
        raise ValueError("Invalid pronunciation dictionary: must be a non-empty JSON object")

    # Structured v2 format
    if "entries" in data or data.get("schema_version") == 2:
        raw_entries = data.get("entries")
        if not isinstance(raw_entries, list) or not raw_entries:
            raise ValueError("Invalid structured pronunciation dictionary: 'entries' must be a non-empty list")
        policy = data.get("policy") or {}
        if not isinstance(policy, dict):
            raise ValueError("Invalid pronunciation dictionary: 'policy' must be an object")
        extra_forbidden = policy.get("forbidden_rewrites") or {}
        entries: List[Dict[str, Any]] = []
        seen_terms = set()
        for item in raw_entries:
            if not isinstance(item, dict):
                raise ValueError("Each pronunciation dictionary entry must be a JSON object")
            term = item.get("term")
            if not isinstance(term, str) or not term.strip():
                raise ValueError("Pronunciation entry missing non-empty string 'term'")
            term = term.strip()
            case_sensitive = bool(item.get("case_sensitive", True))
            dedup_key = (term if case_sensitive else term.casefold(), case_sensitive)
            if dedup_key in seen_terms:
                raise ValueError(f"Duplicate pronunciation entry for term {term!r}")
            seen_terms.add(dedup_key)

            approved = bool(item.get("approved", False))
            status = str(item.get("status") or ("approved" if approved else "candidate_needs_review"))
            approved_spoken = item.get("approved_spoken")
            if approved:
                if not isinstance(approved_spoken, str) or not approved_spoken.strip():
                    raise ValueError(
                        f"Approved pronunciation entry {term!r} requires non-empty 'approved_spoken'"
                    )
                _check_forbidden_rewrite(term, approved_spoken, extra_forbidden)
            else:
                if status == "approved":
                    raise ValueError(
                        f"Unapproved entry {term!r} cannot have status='approved'"
                    )

            candidates_raw = item.get("candidates") or []
            if not isinstance(candidates_raw, list):
                raise ValueError(f"Entry {term!r} 'candidates' must be a list")
            candidates: List[Dict[str, Any]] = []
            for idx, cand in enumerate(candidates_raw):
                if isinstance(cand, str):
                    spoken_val = cand.strip()
                    cand_obj = {"id": f"cand_{idx + 1}", "spoken": spoken_val, "note": ""}
                elif isinstance(cand, dict):
                    spoken_val = str(cand.get("spoken", "")).strip()
                    cand_obj = {
                        "id": str(cand.get("id") or f"cand_{idx + 1}"),
                        "spoken": spoken_val,
                        "note": str(cand.get("note") or ""),
                    }
                else:
                    raise ValueError(f"Invalid candidate in entry {term!r}")
                if not spoken_val:
                    raise ValueError(f"Empty candidate spoken form in entry {term!r}")
                _check_forbidden_rewrite(term, spoken_val, extra_forbidden)
                candidates.append(cand_obj)

            entries.append(
                {
                    "term": term,
                    "category": str(item.get("category") or "foreign_name"),
                    "language": str(item.get("language") or "unknown"),
                    "case_sensitive": case_sensitive,
                    "protect_in_chunking": bool(item.get("protect_in_chunking", " " in term or ":" in term)),
                    "approved": approved,
                    "status": status,
                    "approved_spoken": approved_spoken.strip() if isinstance(approved_spoken, str) and approved_spoken.strip() else None,
                    "candidates": candidates,
                    "audio_samples": list(item.get("audio_samples") or []),
                    "notes": str(item.get("notes") or ""),
                }
            )
        entries.sort(key=lambda e: (-len(e["term"]), e["term"]))
        return {
            "schema_version": int(data.get("schema_version", 2)),
            "version": str(data.get("version") or "2.0-unversioned"),
            "legacy_flat_format": False,
            "policy": policy,
            "entries": entries,
        }

    # Legacy flat dict format: {"term": "spoken", ...}
    if not all(
        isinstance(k, str) and k.strip() and isinstance(v, str) and v.strip()
        for k, v in data.items()
    ):
        raise ValueError("Invalid pronunciation dictionary")
    entries = []
    for k, v in data.items():
        term = k.strip()
        spoken = v.strip()
        _check_forbidden_rewrite(term, spoken)
        entries.append(
            {
                "term": term,
                "category": "custom_rule",
                "language": "custom",
                "case_sensitive": True,
                "protect_in_chunking": " " in term or ":" in term,
                "approved": True,
                "status": "user_flat_override",
                "approved_spoken": spoken,
                "candidates": [{"id": "override", "spoken": spoken, "note": "Legacy V4_PRONUNCIATION flat map"}],
                "audio_samples": [],
                "notes": "Loaded from legacy flat V4_PRONUNCIATION JSON map.",
            }
        )
    entries.sort(key=lambda e: (-len(e["term"]), e["term"]))
    return {
        "schema_version": 1,
        "version": "legacy-flat-v4",
        "legacy_flat_format": True,
        "policy": {"strict_word_boundaries": True, "longest_match_first": True},
        "entries": entries,
    }


def resolve_pronunciation_dict_path(
    path: Optional[str | Path] = None,
    *,
    use_default: bool = True,
) -> Optional[Path]:
    """Resolve active pronunciation dictionary path:
    explicit ``path`` -> ``V4_PRONUNCIATION`` env var -> built-in ``pronunciation_dict.json``.
    """
    if path is not None and str(path).strip():
        resolved = Path(path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Pronunciation dictionary not found: {resolved}")
        return resolved
    env_path = os.getenv("V4_PRONUNCIATION", "").strip()
    if env_path:
        resolved = Path(env_path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"V4_PRONUNCIATION dictionary not found: {resolved}")
        return resolved
    if use_default and DEFAULT_PRONUNCIATION_DICT.is_file():
        return DEFAULT_PRONUNCIATION_DICT
    return None


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=16)
def _load_structured_cached(path_str: str, content_sha256: str, raw_bytes: bytes) -> Dict[str, Any]:
    raw_data = json.loads(raw_bytes.decode("utf-8-sig"))
    parsed = validate_pronunciation_dict(raw_data)
    parsed["path"] = path_str
    parsed["fingerprint"] = content_sha256
    return parsed


def load_pronunciation_dict(
    path: Optional[str | Path] = None,
    *,
    use_default: bool = True,
) -> Optional[Dict[str, Any]]:
    """Load and validate the active pronunciation dictionary (cached by content SHA-256).

    Keying by content SHA-256 instead of ``(mtime_ns, size)`` avoids stale cache hits
    on coarse-mtime filesystems (Windows NTFS / Colab Google Drive FUSE) when two edits
    have the exact same byte length.
    """
    resolved = resolve_pronunciation_dict_path(path, use_default=use_default)
    if resolved is None:
        return None
    raw_bytes = resolved.read_bytes()
    content_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    return _load_structured_cached(str(resolved), content_sha256, raw_bytes)


@lru_cache(maxsize=16)
def _compile_rules_cached(path_str: str, content_sha256: str, raw_bytes: bytes):
    parsed = _load_structured_cached(path_str, content_sha256, raw_bytes)
    rules: Dict[str, str] = {}
    patterns: List[str] = []
    for entry in parsed["entries"]:
        if entry["approved"] and entry["approved_spoken"]:
            rules[entry["term"]] = entry["approved_spoken"]
            patterns.append(_term_pattern(entry["term"], entry["case_sensitive"]))
    if not patterns:
        return re.compile(r"(?!x)x"), {}
    return re.compile("|".join(patterns)), rules


def load_rules(path, modified=None):
    """Backwards-compatible loader returning ``(compiled_regex, {term: spoken})``.

    Always validates against file content SHA-256 so same-size, same-mtime edits
    never return stale rules.
    """
    _ = modified  # retained for call-site signature compatibility
    p = Path(path).resolve()
    raw_bytes = p.read_bytes()
    content_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    return _compile_rules_cached(str(p), content_sha256, raw_bytes)


def pronunciation_dict_fingerprint(
    path: Optional[str | Path] = None,
    *,
    use_default: bool = True,
) -> Optional[str]:
    """Return SHA-256 fingerprint of the active pronunciation dictionary file."""
    resolved = resolve_pronunciation_dict_path(path, use_default=use_default)
    if resolved is None:
        return None
    return _file_sha256(resolved)


def pronunciation_dict_info(
    path: Optional[str | Path] = None,
    *,
    use_default: bool = True,
) -> Dict[str, Any]:
    """Return metadata & SHA-256 fingerprint for build/train/resume verification."""
    parsed = load_pronunciation_dict(path, use_default=use_default)
    if parsed is None:
        return {
            "path": None,
            "fingerprint": None,
            "pronunciation_dict_fingerprint": None,
            "version": None,
            "pronunciation_dict_version": None,
            "schema_version": None,
            "entry_count": 0,
            "approved_count": 0,
            "pending_review_count": 0,
            "legacy_flat_format": False,
        }
    entries = parsed["entries"]
    approved_count = sum(1 for e in entries if e["approved"])
    return {
        "path": parsed["path"],
        "fingerprint": parsed["fingerprint"],
        "pronunciation_dict_fingerprint": parsed["fingerprint"],
        "version": parsed["version"],
        "pronunciation_dict_version": parsed["version"],
        "schema_version": parsed["schema_version"],
        "entry_count": len(entries),
        "approved_count": approved_count,
        "pending_review_count": len(entries) - approved_count,
        "legacy_flat_format": parsed["legacy_flat_format"],
    }


def protected_phrases(
    dict_path: Optional[str | Path] = None,
    *,
    use_default: bool = True,
) -> List[str]:
    """Return multi-word phrases & proper names from the dictionary to keep intact when chunking."""
    parsed = load_pronunciation_dict(dict_path, use_default=use_default)
    if not parsed:
        return []
    phrases: List[str] = []
    for e in parsed["entries"]:
        if e.get("protect_in_chunking") or " " in e["term"] or ":" in e["term"]:
            phrases.append(e["term"])
    return phrases


def _compile_entry_matcher(entries: Sequence[Dict[str, Any]]) -> Tuple[Optional[re.Pattern], List[Dict[str, Any]]]:
    ordered = sorted(entries, key=lambda e: (-len(e["term"]), e["term"]))
    if not ordered:
        return None, []
    pattern = re.compile("|".join(_term_pattern(e["term"], e["case_sensitive"]) for e in ordered))
    return pattern, ordered


def _match_entry(matched_text: str, ordered_entries: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for e in ordered_entries:
        if e["case_sensitive"]:
            if matched_text == e["term"]:
                return e
        else:
            if matched_text.casefold() == e["term"].casefold():
                return e
    return None


def apply_pronunciation_rules(
    display_text: str,
    *,
    dict_path: Optional[str | Path] = None,
    candidate_overrides: Optional[Mapping[str, str]] = None,
    apply_unapproved: bool = False,
    use_default_dict: bool = True,
) -> Dict[str, Any]:
    """Transform ``display_text`` -> ``spoken_text`` with full audit trail.

    - Preserves ``display_text`` completely untouched.
    - Matches longest-match-first with strict word/token boundaries.
    - Leaves inline cues ``[...]`` and ``<...>`` untouched.
    - Never auto-applies unapproved dictionary candidates unless explicitly
      overridden via ``candidate_overrides`` (for A/B comparison) or
      ``apply_unapproved=True``.
    - Strictly rejects forbidden rewrites (e.g. ``Al`` -> ``AI`` / ``ây ai`` / ``An``).
    """
    parsed = load_pronunciation_dict(dict_path, use_default=use_default_dict)
    extra_forbidden = (parsed or {}).get("policy", {}).get("forbidden_rewrites")
    entries: List[Dict[str, Any]] = [dict(e) for e in (parsed["entries"] if parsed else [])]

    overrides_by_term: Dict[str, str] = {}
    if candidate_overrides:
        for k, v in candidate_overrides.items():
            term = str(k).strip()
            spoken = str(v).strip()
            if not term or not spoken:
                raise ValueError("candidate_overrides keys and values must be non-empty strings")
            _check_forbidden_rewrite(term, spoken, extra_forbidden)
            overrides_by_term[term] = spoken
            # Add synthetic entry if override term isn't already in dictionary
            if not any(
                (e["term"] == term if e["case_sensitive"] else e["term"].casefold() == term.casefold())
                for e in entries
            ):
                entries.append(
                    {
                        "term": term,
                        "category": "candidate_override",
                        "language": "custom",
                        "case_sensitive": True,
                        "protect_in_chunking": " " in term or ":" in term,
                        "approved": False,
                        "status": "candidate_needs_review",
                        "approved_spoken": None,
                        "candidates": [{"id": "override", "spoken": spoken, "note": "Explicit A/B override"}],
                        "audio_samples": [],
                        "notes": "",
                    }
                )

    pattern, ordered = _compile_entry_matcher(entries)
    if pattern is None:
        return {
            "display_text": display_text,
            "spoken_text": display_text,
            "applied_rules": [],
            "unapproved_matches": [],
            "dict_info": pronunciation_dict_info(dict_path, use_default=use_default_dict),
        }

    applied_rules: List[Dict[str, Any]] = []
    unapproved_matches: List[Dict[str, Any]] = []
    parts = _INLINE_TAG_SPLIT_RE.split(display_text)

    for i in range(0, len(parts), 2):
        segment = parts[i]
        if not segment:
            continue

        def _replace(m: re.Match) -> str:
            matched = m.group(0)
            entry = _match_entry(matched, ordered)
            if entry is None:
                return matched
            term = entry["term"]

            # 1. Explicit A/B candidate override takes precedence when provided
            override_val = overrides_by_term.get(term)
            if override_val is None and not entry["case_sensitive"]:
                for ok, ov in overrides_by_term.items():
                    if ok.casefold() == term.casefold():
                        override_val = ov
                        break
            if override_val is not None:
                applied_rules.append(
                    {
                        "matched": matched,
                        "term": term,
                        "spoken": override_val,
                        "approved": False,
                        "status": "candidate_override_for_comparison",
                        "source": "candidate_overrides",
                    }
                )
                return override_val

            # 2. Approved human-reviewed rule (or legacy flat V4_PRONUNCIATION rule)
            if entry["approved"] and entry["approved_spoken"]:
                applied_rules.append(
                    {
                        "matched": matched,
                        "term": term,
                        "spoken": entry["approved_spoken"],
                        "approved": True,
                        "status": entry["status"],
                        "source": (parsed or {}).get("path"),
                    }
                )
                return entry["approved_spoken"]

            # 3. Unapproved entry: DO NOT silently rewrite unless explicitly forced
            unapproved_matches.append(
                {
                    "matched": matched,
                    "term": term,
                    "approved": False,
                    "status": entry["status"],
                    "candidates": [c["spoken"] for c in entry.get("candidates", [])],
                    "kept_original": not apply_unapproved,
                }
            )
            if apply_unapproved and entry.get("candidates"):
                chosen = entry["candidates"][0]["spoken"]
                applied_rules.append(
                    {
                        "matched": matched,
                        "term": term,
                        "spoken": chosen,
                        "approved": False,
                        "status": "unapproved_forced_test",
                        "source": (parsed or {}).get("path"),
                    }
                )
                return chosen
            return matched

        parts[i] = pattern.sub(_replace, segment)

    return {
        "display_text": display_text,
        "spoken_text": "".join(parts),
        "applied_rules": applied_rules,
        "unapproved_matches": unapproved_matches,
        "dict_info": pronunciation_dict_info(dict_path, use_default=use_default_dict),
    }


def spoken_form(
    text: str,
    *,
    dict_path: Optional[str | Path] = None,
    candidate_overrides: Optional[Mapping[str, str]] = None,
    apply_unapproved: bool = False,
    profile: str = "v5_natural",
) -> str:
    """Return Stage-2 ``spoken_text`` from ``display_text``.

    Backwards-compatible with ``V4_PRONUNCIATION`` flat JSON files and
    preserves ``[bracket]`` / ``<angle>`` inline tags.
    """
    use_default = profile != "v4_legacy"
    result = apply_pronunciation_rules(
        text,
        dict_path=dict_path,
        candidate_overrides=candidate_overrides,
        apply_unapproved=apply_unapproved,
        use_default_dict=use_default,
    )
    return result["spoken_text"]


def phones_for_text(
    text: str,
    *,
    dict_path: Optional[str | Path] = None,
    candidate_overrides: Optional[Mapping[str, str]] = None,
    profile: str = "v5_natural",
) -> str:
    """Run shared Stage 1->2->3->4 phonemization (identical in train/prepare and inference)."""
    spoken = spoken_form(
        text,
        dict_path=dict_path,
        candidate_overrides=candidate_overrides,
        profile=profile,
    )
    from vieneu_utils.phonemize_text import _phonemize_cached, phonemize_text_with_emotions

    if "[" in spoken or "<|emotion_" in spoken:
        # Explicit nonverbal cues keep the SDK's specialized token mapping.
        return phonemize_text_with_emotions(spoken)
    return _phonemize_cached(spoken, punc_norm=False)


def prepare_text_stages(
    display_text: str,
    *,
    dict_path: Optional[str | Path] = None,
    candidate_overrides: Optional[Mapping[str, str]] = None,
    profile: str = "v5_natural",
    require_phonemes: bool = True,
    log_path: Optional[str | Path] = None,
    chunk_index: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute the explicit 4-stage pipeline:
    ``display_text`` -> ``spoken_text`` -> ``normalized_text`` -> ``phonemes``.

    When ``require_phonemes=False`` and ``sea-g2p`` is not installed locally,
    returns ``normalized_text=None`` and ``phonemes=None`` with
    ``sea_g2p_available=False`` rather than faking SEA-G2P output.
    """
    use_default = profile != "v4_legacy"
    stage2 = apply_pronunciation_rules(
        display_text,
        dict_path=dict_path,
        candidate_overrides=candidate_overrides,
        use_default_dict=use_default,
    )
    spoken = stage2["spoken_text"]
    dinfo = stage2["dict_info"]

    from vieneu_utils.phonemize_text import (
        is_sea_g2p_available,
        normalize_text_stage,
        _phonemize_cached,
        phonemize_text_with_emotions,
    )

    sea_ok = is_sea_g2p_available()
    normalized: Optional[str] = None
    phones: Optional[str] = None
    phonemizer_backend = "sea_g2p" if sea_ok else "unavailable"

    if sea_ok or require_phonemes:
        # Calls real SEA-G2P (raises clear ImportError if sea_g2p is missing and require_phonemes=True)
        normalized = normalize_text_stage(spoken, punc_norm=False, keep_cues=True)
        if "[" in spoken or "<|emotion_" in spoken:
            phones = phonemize_text_with_emotions(spoken)
        else:
            phones = _phonemize_cached(spoken, punc_norm=False)

    record = {
        "display_text": display_text,
        "spoken_text": spoken,
        "normalized_text": normalized,
        "phonemes": phones,
        "phones_for_text": phones,
        "profile": profile,
        "pronunciation_dict_path": dinfo["path"],
        "pronunciation_dict_version": dinfo["version"],
        "pronunciation_dict_fingerprint": dinfo["fingerprint"],
        "applied_rules": stage2["applied_rules"],
        "unapproved_matches": stage2["unapproved_matches"],
        "candidate_overrides": dict(candidate_overrides) if candidate_overrides else {},
        "sea_g2p_available": sea_ok,
        "phonemizer_backend": phonemizer_backend,
    }
    if log_path is not None:
        log_phones_for_text(record, log_path=log_path, chunk_index=chunk_index)
    return record


def log_phones_for_text(
    stage_record: Mapping[str, Any],
    *,
    log_path: Optional[str | Path] = None,
    chunk_index: Optional[int] = None,
) -> Dict[str, Any]:
    """Persist and log ``phones_for_text`` + 4-stage provenance BEFORE inference."""
    entry = {
        "chunk_index": chunk_index,
        "display_text": stage_record.get("display_text"),
        "spoken_text": stage_record.get("spoken_text"),
        "normalized_text": stage_record.get("normalized_text"),
        "phones_for_text": stage_record.get("phones_for_text", stage_record.get("phonemes")),
        "pronunciation_dict_version": stage_record.get("pronunciation_dict_version"),
        "pronunciation_dict_fingerprint": stage_record.get("pronunciation_dict_fingerprint"),
        "applied_rules": stage_record.get("applied_rules", []),
        "unapproved_matches": stage_record.get("unapproved_matches", []),
        "sea_g2p_available": stage_record.get("sea_g2p_available"),
    }
    logger.info(
        "phones_for_text chunk=%s display=%r spoken=%r phones=%r dict_fp=%s",
        chunk_index,
        entry["display_text"],
        entry["spoken_text"],
        entry["phones_for_text"],
        entry["pronunciation_dict_fingerprint"],
    )
    if log_path is not None:
        p = Path(log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def compare_pronunciation_candidates(
    display_text: str,
    term: Optional[str] = None,
    *,
    dict_path: Optional[str | Path] = None,
    include_phonemes: bool = True,
) -> List[Dict[str, Any]]:
    """Generate side-by-side candidate comparisons (e.g. ``Al`` vs ``A-l`` vs ``A ru``)
    without treating any unapproved candidate as approved.
    """
    parsed = load_pronunciation_dict(dict_path, use_default=True)
    if not parsed:
        return []
    entries = parsed["entries"]
    if term is not None:
        selected = [
            e
            for e in entries
            if (e["term"] == term if e["case_sensitive"] else e["term"].casefold() == term.casefold())
        ]
    else:
        stage2 = apply_pronunciation_rules(display_text, dict_path=dict_path, use_default_dict=True)
        matched_terms = {m["term"] for m in stage2["unapproved_matches"]} | {
            r["term"] for r in stage2["applied_rules"]
        }
        selected = [e for e in entries if e["term"] in matched_terms]

    comparisons: List[Dict[str, Any]] = []
    for entry in selected:
        for cand in entry.get("candidates", []):
            stages = prepare_text_stages(
                display_text,
                dict_path=dict_path,
                candidate_overrides={entry["term"]: cand["spoken"]},
                require_phonemes=False,
            )
            comparisons.append(
                {
                    "term": entry["term"],
                    "candidate_id": cand["id"],
                    "candidate_spoken": cand["spoken"],
                    "candidate_note": cand.get("note", ""),
                    "approved": bool(entry["approved"] and entry.get("approved_spoken") == cand["spoken"]),
                    "status": "approved" if (entry["approved"] and entry.get("approved_spoken") == cand["spoken"]) else "candidate_needs_review",
                    "display_text": stages["display_text"],
                    "spoken_text": stages["spoken_text"],
                    "normalized_text": stages["normalized_text"] if include_phonemes else None,
                    "phones_for_text": stages["phones_for_text"] if include_phonemes else None,
                    "sea_g2p_available": stages["sea_g2p_available"],
                    "pronunciation_dict_fingerprint": stages["pronunciation_dict_fingerprint"],
                }
            )
    return comparisons


def detect_english_and_foreign_terms(
    text: str,
    *,
    dict_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Detect English words/phrases and foreign proper nouns in ``text`` for prosody tagging."""
    if not text or not text.strip():
        return {"english": [], "foreign_names": [], "has_english": False, "has_foreign_name": False}

    english: List[str] = []
    foreign_names: List[str] = []
    seen_en = set()
    seen_fn = set()

    # 1. Exact dictionary matches (longest-match-first, word-bounded)
    parsed = load_pronunciation_dict(dict_path, use_default=True)
    if parsed:
        pattern, ordered = _compile_entry_matcher(parsed["entries"])
        if pattern is not None:
            for part in _INLINE_TAG_SPLIT_RE.split(text)[::2]:
                for m in pattern.finditer(part):
                    entry = _match_entry(m.group(0), ordered)
                    if not entry:
                        continue
                    cat = entry.get("category", "")
                    val = m.group(0)
                    if cat == "english":
                        if val.casefold() not in seen_en:
                            english.append(val)
                            seen_en.add(val.casefold())
                    elif cat == "foreign_name":
                        if val not in seen_fn:
                            foreign_names.append(val)
                            seen_fn.add(val)

    # 2. Conservative token-level heuristics for unlisted English / foreign names
    for part in _INLINE_TAG_SPLIT_RE.split(text)[::2]:
        for raw_tok in re.findall(r"[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9':-]*", part):
            if not raw_tok.isascii():
                continue
            low = raw_tok.casefold()
            if low in _VI_COMMON_UNACCENTED:
                continue
            if low in seen_en or raw_tok in seen_fn:
                continue
            if low in _KNOWN_ENGLISH_WORDS:
                english.append(raw_tok)
                seen_en.add(low)
            elif ":" in raw_tok or any(ch in _FOREIGN_ONLY_LETTERS for ch in raw_tok):
                if raw_tok[0].isupper():
                    foreign_names.append(raw_tok)
                    seen_fn.add(raw_tok)
                else:
                    english.append(raw_tok)
                    seen_en.add(low)
            elif len(raw_tok) >= 4 and _ENGLISH_SUFFIX_OR_CLUSTER_RE.search(raw_tok):
                if raw_tok[0].isupper():
                    foreign_names.append(raw_tok)
                    seen_fn.add(raw_tok)
                else:
                    english.append(raw_tok)
                    seen_en.add(low)

    return {
        "english": english,
        "foreign_names": foreign_names,
        "has_english": bool(english),
        "has_foreign_name": bool(foreign_names),
    }
