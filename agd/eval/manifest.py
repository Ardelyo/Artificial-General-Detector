"""Evaluation manifests: JSONL files that pin every item to a sha256, with no fallback.

A manifest that is missing, malformed, empty, internally inconsistent, or that points at data that
does not hash to what it claims raises ``ManifestError``. Nothing is ever substituted.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal

_REQUIRED = ("id", "sha256", "label", "domain", "source")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(Exception):
    """A manifest (or an item it references) is missing, malformed, or fails verification."""


@dataclass(frozen=True)
class ManifestItem:
    id: str
    sha256: str
    label: Literal["human", "ai"]
    domain: str
    source: str
    text: str | None
    path: Path | None

    def read_bytes(self) -> bytes:
        if self.text is not None:
            return self.text.encode("utf-8")
        if self.path is None:
            raise ManifestError(f"item {self.id!r} has neither text nor path")
        try:
            return self.path.read_bytes()
        except OSError as exc:
            raise ManifestError(f"item {self.id!r}: cannot read {self.path}: {exc}") from exc

    def payload(self) -> str | bytes:
        """The inline text if set, otherwise the raw bytes of the referenced file."""
        if self.text is not None:
            return self.text
        return self.read_bytes()


def _resolve_item_path(base: Path, rel: str, where: str) -> Path:
    if (
        not rel
        or PurePosixPath(rel).is_absolute()
        or PureWindowsPath(rel).is_absolute()
        or PureWindowsPath(rel).drive
    ):
        raise ManifestError(f"{where}: path must be relative to the manifest directory: {rel!r}")
    joined = base / rel
    try:
        joined.resolve().relative_to(base.resolve())
    except ValueError:
        raise ManifestError(f"{where}: path escapes the manifest directory: {rel!r}") from None
    if not joined.is_file():
        raise ManifestError(f"{where}: referenced file does not exist: {rel!r}")
    return joined


def load_manifest(path: Path, verify: bool = True) -> list[ManifestItem]:
    path = Path(path)
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ManifestError(f"cannot read manifest {path}: {exc}") from exc

    base = path.parent
    items: list[ManifestItem] = []
    seen_ids: set[str] = set()
    sha_owner: dict[str, str] = {}

    for lineno, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path}: line {lineno}"
        try:
            obj = json.loads(line)
        except (ValueError, RecursionError) as exc:
            raise ManifestError(f"{where}: malformed JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ManifestError(f"{where}: each line must be a JSON object")
        missing = [k for k in _REQUIRED if k not in obj]
        if missing:
            raise ManifestError(f"{where}: missing key(s): {', '.join(missing)}")
        for key in _REQUIRED:
            if not isinstance(obj[key], str) or not obj[key]:
                raise ManifestError(f"{where}: {key!r} must be a non-empty string")
        if ("text" in obj) == ("path" in obj):
            raise ManifestError(f"{where}: exactly one of 'text' or 'path' is required")
        label = obj["label"]
        if label not in ("human", "ai"):
            raise ManifestError(f"{where}: invalid label {label!r} (expected 'human' or 'ai')")
        sha = obj["sha256"]
        if not _SHA_RE.match(sha):
            raise ManifestError(f"{where}: sha256 must be 64 lowercase hex characters")
        item_id = obj["id"]
        if item_id in seen_ids:
            raise ManifestError(f"{where}: duplicate id {item_id!r}")
        if sha in sha_owner:
            raise ManifestError(
                f"{where}: sha256 of {item_id!r} duplicates item {sha_owner[sha]!r} "
                "(duplicated content would leak between splits)"
            )

        text: str | None = None
        item_path: Path | None = None
        if "text" in obj:
            if not isinstance(obj["text"], str):
                raise ManifestError(f"{where}: 'text' must be a string")
            text = obj["text"]
            data_for_hash = text.encode("utf-8") if verify else b""
        else:
            if not isinstance(obj["path"], str):
                raise ManifestError(f"{where}: 'path' must be a string")
            item_path = _resolve_item_path(base, obj["path"], where)
            data_for_hash = b""
            if verify:
                try:
                    data_for_hash = item_path.read_bytes()
                except OSError as exc:
                    raise ManifestError(f"{where}: cannot read {item_path}: {exc}") from exc
        if verify:
            actual = hashlib.sha256(data_for_hash).hexdigest()
            if actual != sha:
                raise ManifestError(
                    f"{where}: sha256 mismatch for {item_id!r}: manifest says {sha}, content is {actual}"
                )

        seen_ids.add(item_id)
        sha_owner[sha] = item_id
        items.append(
            ManifestItem(
                id=item_id,
                sha256=sha,
                label=label,
                domain=obj["domain"],
                source=obj["source"],
                text=text,
                path=item_path,
            )
        )

    if not items:
        raise ManifestError(f"{path}: manifest is empty")
    return items
