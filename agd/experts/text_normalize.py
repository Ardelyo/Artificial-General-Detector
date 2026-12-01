"""Deterministic text normalization applied before any text expert runs."""

from __future__ import annotations

import re
import unicodedata

NORMALIZATION_VERSION = "nfkc-zw/1"

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"))
_WS_RUN = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """NFKC-normalize, drop zero-width characters, collapse whitespace, strip."""
    text = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    return _WS_RUN.sub(" ", text).strip()
