"""Frozen Bengali scoring normaliser (identical to bench_score.norm of the public bengali-asr-benchmark harness).

normalize(): strip the punctuation set below (replaced by spaces), collapse whitespace, Unicode NFC. Nothing else:
digits, zero-width characters and spelling variants are left as they are, for reference and hypothesis alike.
sha256 of the original frozen file this function was copied from: 75e2f629...1ef60b23 (function body unchanged).
"""
import re
import unicodedata

_PUNCT = re.compile(r"[\"“”‘’'।,.!?;:()\[\]{}—–\-]")


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", re.sub(r"\s+", " ", _PUNCT.sub(" ", text or "")).strip())
