"""Domain identifiers (e.g. ``text:en:general``): one pattern shared by gateway, CLI and store."""

from __future__ import annotations

import re

DOMAIN_PATTERN = r"^[A-Za-z0-9:_.-]{1,64}$"
_DOMAIN_RE = re.compile(DOMAIN_PATTERN)


def validate_domain(domain: object) -> str:
    """Return `domain` unchanged if it matches DOMAIN_PATTERN; raise ValueError otherwise.

    The pattern excludes "/" and whitespace, so a valid domain can never escape a directory
    when used in a file name.
    """
    if not isinstance(domain, str) or not _DOMAIN_RE.fullmatch(domain):
        raise ValueError(f"invalid domain {domain!r}: must match {DOMAIN_PATTERN}")
    return domain
