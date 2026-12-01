"""Deterministic text normalization applied before any text expert runs."""

from __future__ import annotations

import re
import unicodedata

NORMALIZATION_VERSION = "nfkc-zw/2"

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"))
_WS_RUN = re.compile(r"\s+")
# One pass already reaches the fixed point for every input we know of; the bound only guards
# against an unforeseen Unicode interaction ever looping forever.
_MAX_PASSES = 8


def _one_pass(text: str) -> str:
    # Zero-width characters are removed BEFORE NFKC: one sitting between a base letter and a
    # combining mark would otherwise block composition, and removing it afterwards would leave
    # a non-NFKC string, so normalizing twice would change the text (and its hash) again.
    text = unicodedata.normalize("NFKC", text.translate(_ZERO_WIDTH)).translate(_ZERO_WIDTH)
    return _WS_RUN.sub(" ", text).strip()


def normalize_text(text: str) -> str:
    """Drop zero-width characters, NFKC-normalize, collapse whitespace, strip; idempotent.

    The transformation is repeated until the text no longer changes, so
    ``normalize_text(normalize_text(s)) == normalize_text(s)`` for every ``s``.
    """
    for _ in range(_MAX_PASSES):
        new = _one_pass(text)
        if new == text:
            break
        text = new
    return text
