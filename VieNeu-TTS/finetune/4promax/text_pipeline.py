"""Shared supervised/inference phonemization without forced short-question periods."""


def phones_for_text(text):
    from vieneu_utils.phonemize_text import _phonemize_cached, phonemize_text_with_emotions
    if "[" in text or "<|emotion_" in text:
        # Explicit nonverbal cues keep the SDK's specialized token mapping.
        return phonemize_text_with_emotions(text)
    return _phonemize_cached(text,punc_norm=False)
