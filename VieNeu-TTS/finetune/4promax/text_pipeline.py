"""Shared supervised/inference phonemization without forced short-question periods."""


import json
import os
import re
from pathlib import Path
from functools import lru_cache


@lru_cache(maxsize=8)
def load_rules(path, modified):
    rules = json.loads(Path(path).read_text("utf-8-sig"))
    if not isinstance(rules, dict) or not rules or not all(
        isinstance(k,str) and k.strip() and isinstance(v,str) and v.strip()
        for k,v in rules.items()
    ):
        raise ValueError("Invalid pronunciation dictionary")
    keys = "|".join(map(re.escape, sorted(rules,key=len,reverse=True)))
    return re.compile(r"(?<!\w)(?:" + keys + r")(?!\w)"), rules


def spoken_form(text):
    path = os.getenv("V4_PRONUNCIATION")
    if not path:
        return text
    pattern, rules = load_rules(path, Path(path).stat().st_mtime_ns)
    parts = re.split(r"(\[[^]]*\]|<[^>]*>)", text)
    for i in range(0,len(parts),2):
        parts[i] = pattern.sub(lambda m:rules[m.group()],parts[i])
    return "".join(parts)


def phones_for_text(text):
    text = spoken_form(text)
    from vieneu_utils.phonemize_text import _phonemize_cached, phonemize_text_with_emotions
    if "[" in text or "<|emotion_" in text:
        # Explicit nonverbal cues keep the SDK's specialized token mapping.
        return phonemize_text_with_emotions(text)
    return _phonemize_cached(text,punc_norm=False)
