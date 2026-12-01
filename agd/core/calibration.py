"""Human-null calibration: frozen human score distributions with integrity-checked storage.

A calibrator holds the sorted scores one expert produced on a frozen human corpus for one domain.
It turns a raw expert score into a conformal p-value and an e-value. Calibration files are the
validity anchor of the system, so loading is strict: any corrupt, tampered, or inconsistent file
raises `CalibrationError` and is never used.
"""

from __future__ import annotations

import contextlib
import datetime
import functools
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import numpy as np

from agd.core.abstention import KnnOOD
from agd.core.domain import validate_domain
from agd.core.evalue import conditional_p_value, conformal_p_value, p_to_e

MIN_CALIBRATION_SIZE = 200
SCHEMA = "agd.calibration/1"

_PAYLOAD_KEYS = frozenset(
    {
        "schema",
        "expert_id",
        "expert_version",
        "domain",
        "corpus_id",
        "frozen_at",
        "scores",
        "item_sha256",
        "ood",
        "min_units",
    }
)


class CalibrationError(Exception):
    """A calibration could not be built, saved, or loaded safely."""


def calibration_filename(expert_id: str, domain: str) -> str:
    return f"{expert_id}__{domain.replace(':', '-')}.json"


def _canonical_sha256(payload: dict[str, Any]) -> str:
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _check_ood(ood: KnnOOD) -> None:
    ref = ood.reference
    if ref.ndim != 2 or ref.shape[0] == 0 or not np.all(np.isfinite(ref)):
        raise CalibrationError("ood reference must be a finite non-empty 2-D array")
    if not 1 <= ood.k < ref.shape[0]:
        raise CalibrationError("ood k must satisfy 1 <= k < len(reference)")
    if not math.isfinite(ood.threshold):
        raise CalibrationError("ood threshold must be finite")


@dataclass(frozen=True)
class HumanNullCalibrator:
    """Sorted human-null scores for one (expert, domain), frozen on a named corpus.

    Equality compares every field, including the OOD detector (via `KnnOOD.to_dict()`, since
    `KnnOOD` itself defines no `__eq__`); `ood` is excluded from the generated dataclass
    comparison and handled in the explicit `__eq__` below.

    `min_units` records the abstention filter used when fitting: only items with at least this
    many units were scored. The gateway abstains (too short) below it, so served items pass the
    same filter as the calibration items (conformal validity needs exchangeable populations).
    """

    expert_id: str
    expert_version: str
    domain: str
    corpus_id: str
    frozen_at: str
    scores: tuple[float, ...]
    item_sha256: frozenset[str]
    ood: KnnOOD | None = field(default=None, compare=False)
    min_units: int = 1

    def __post_init__(self) -> None:
        for name in ("expert_id", "expert_version", "domain", "corpus_id", "frozen_at"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise CalibrationError(f"{name} must be a string")
        for name in ("expert_id", "domain", "corpus_id"):
            if not getattr(self, name):
                raise CalibrationError(f"{name} must be non-empty")
        try:
            validate_domain(self.domain)
        except ValueError as exc:
            raise CalibrationError(str(exc)) from exc
        if (
            isinstance(self.min_units, bool)
            or not isinstance(self.min_units, int)
            or self.min_units < 1
        ):
            raise CalibrationError(f"min_units must be an integer >= 1, got {self.min_units!r}")
        try:
            datetime.date.fromisoformat(self.frozen_at)
        except ValueError as exc:
            raise CalibrationError(f"frozen_at is not an ISO date: {self.frozen_at!r}") from exc

        try:
            scores = tuple(self.scores)
            if any(isinstance(s, bool) or not isinstance(s, (int, float)) for s in scores):
                raise CalibrationError("scores must be numbers")
            scores = tuple(float(s) for s in scores)
        except TypeError as exc:
            raise CalibrationError("scores must be a sequence of numbers") from exc
        if len(scores) < MIN_CALIBRATION_SIZE:
            raise CalibrationError(
                f"need at least {MIN_CALIBRATION_SIZE} calibration scores, got {len(scores)}"
            )
        if not all(math.isfinite(s) for s in scores):
            raise CalibrationError("scores must all be finite")
        if any(a > b for a, b in pairwise(scores)):
            raise CalibrationError("scores must be sorted ascending")

        try:
            hashes = frozenset(self.item_sha256)
        except TypeError as exc:
            raise CalibrationError("item_sha256 must be a collection of strings") from exc
        if not all(isinstance(h, str) for h in hashes):
            raise CalibrationError("item_sha256 must contain only strings")
        if len(hashes) != len(scores):
            raise CalibrationError(
                f"item_sha256 has {len(hashes)} distinct entries for {len(scores)} scores"
            )

        if self.ood is not None:
            if not isinstance(self.ood, KnnOOD):
                raise CalibrationError("ood must be a KnnOOD or None")
            _check_ood(self.ood)

        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "item_sha256", hashes)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HumanNullCalibrator):
            return NotImplemented
        ood_a = None if self.ood is None else self.ood.to_dict()
        ood_b = None if other.ood is None else other.ood.to_dict()
        return (
            self.expert_id == other.expert_id
            and self.expert_version == other.expert_version
            and self.domain == other.domain
            and self.corpus_id == other.corpus_id
            and self.frozen_at == other.frozen_at
            and self.scores == other.scores
            and self.item_sha256 == other.item_sha256
            and self.min_units == other.min_units
            and ood_a == ood_b
        )

    # Explicit: defining __eq__ would otherwise drop the dataclass-generated __hash__ semantics.
    # ood is intentionally left out of the hash (equal objects still hash equal).
    def __hash__(self) -> int:
        return hash(
            (
                self.expert_id,
                self.expert_version,
                self.domain,
                self.corpus_id,
                self.frozen_at,
                self.scores,
                self.item_sha256,
                self.min_units,
            )
        )

    @classmethod
    def fit(
        cls,
        scores: Sequence[float],
        *,
        expert_id: str,
        expert_version: str,
        domain: str,
        corpus_id: str,
        frozen_at: str,
        item_sha256: Iterable[str],
        embeddings: Sequence[Sequence[float]] | None = None,
        min_units: int = 1,
    ) -> HumanNullCalibrator:
        scores = list(scores)
        item_sha256 = list(item_sha256)
        if len(scores) < MIN_CALIBRATION_SIZE:
            raise CalibrationError(
                f"need at least {MIN_CALIBRATION_SIZE} calibration scores, got {len(scores)}"
            )
        if len(item_sha256) != len(scores):
            raise CalibrationError(
                f"item_sha256 has {len(item_sha256)} entries for {len(scores)} scores"
            )
        try:
            finite = all(math.isfinite(s) for s in scores)
        except TypeError as exc:
            raise CalibrationError("scores must be numbers") from exc
        if not finite:
            raise CalibrationError("scores must all be finite")
        ood: KnnOOD | None = None
        if embeddings is not None:
            if len(embeddings) != len(scores):
                raise CalibrationError(
                    f"embeddings has {len(embeddings)} rows for {len(scores)} scores"
                )
            try:
                ood = KnnOOD.fit(embeddings)
            except (ValueError, TypeError) as exc:
                raise CalibrationError(f"could not fit OOD detector: {exc}") from exc
        return cls(
            expert_id=expert_id,
            expert_version=expert_version,
            domain=domain,
            corpus_id=corpus_id,
            frozen_at=frozen_at,
            scores=tuple(sorted(float(s) for s in scores)),
            item_sha256=frozenset(item_sha256),
            ood=ood,
            min_units=min_units,
        )

    def evaluate(
        self,
        raw_score: float,
        mode: Literal["marginal", "conditional"] = "marginal",
        delta: float = 1e-3,
    ) -> tuple[float, float]:
        """Return (p-value, e-value) for a raw expert score against the human null."""
        if mode not in ("marginal", "conditional"):
            raise ValueError(f"unknown mode: {mode!r}")
        if not math.isfinite(raw_score):
            raise ValueError("raw_score must be finite")
        if mode == "marginal":
            p = conformal_p_value(raw_score, self.scores)
        else:
            p = conditional_p_value(raw_score, self.scores, delta)
        return p, p_to_e(p)

    def _payload(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "expert_id": self.expert_id,
            "expert_version": self.expert_version,
            "domain": self.domain,
            "corpus_id": self.corpus_id,
            "frozen_at": self.frozen_at,
            "scores": list(self.scores),
            "item_sha256": sorted(self.item_sha256),
            "ood": None if self.ood is None else self.ood.to_dict(),
            "min_units": self.min_units,
        }

    @functools.cached_property
    def content_sha256(self) -> str:
        """Canonical content hash, identical to the `content_sha256` field save() writes.

        Cached: the instance is frozen, and the gateway reports it on every request.
        """
        return _canonical_sha256(self._payload())

    def save(self, path: Path) -> None:
        """Write the calibration atomically (temp file in the same directory, then rename)."""
        path = Path(path)
        payload = self._payload()
        document = {**payload, "content_sha256": _canonical_sha256(payload)}
        text = json.dumps(document)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(text)
                    fh.flush()
                    os.fsync(fh.fileno())
                # mkstemp creates 0600; a gateway running as another user must be able to read it.
                os.chmod(tmp_name, 0o644)
                os.replace(tmp_name, path)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)
                raise
        except OSError as exc:
            raise CalibrationError(f"could not write calibration {path}: {exc}") from exc

    @classmethod
    def load(cls, path: Path) -> HumanNullCalibrator:
        """Load and fully verify a calibration file; raise CalibrationError on any problem."""
        path = Path(path)
        try:
            raw = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise CalibrationError(f"cannot read calibration {path}: {exc}") from exc
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError) as exc:  # JSONDecodeError is a ValueError
            raise CalibrationError(f"invalid JSON in {path}: {exc}") from exc
        try:
            return cls._from_document(data)
        except CalibrationError:
            raise
        except Exception as exc:  # never leak KeyError/ValueError/TypeError from a bad file
            raise CalibrationError(f"invalid calibration {path}: {exc!r}") from exc

    @classmethod
    def _from_document(cls, data: Any) -> HumanNullCalibrator:
        if not isinstance(data, dict):
            raise CalibrationError("calibration document must be a JSON object")
        if data.get("schema") != SCHEMA:
            raise CalibrationError(f"unsupported schema: {data.get('schema')!r}")
        if set(data) != _PAYLOAD_KEYS | {"content_sha256"}:
            raise CalibrationError("calibration has missing or unexpected keys")
        payload = {k: v for k, v in data.items() if k != "content_sha256"}
        if data["content_sha256"] != _canonical_sha256(payload):
            raise CalibrationError("content hash mismatch: calibration was modified or corrupt")
        ood_raw = payload["ood"]
        ood = None if ood_raw is None else KnnOOD.from_dict(ood_raw)
        if not isinstance(payload["scores"], list) or not isinstance(payload["item_sha256"], list):
            raise CalibrationError("scores and item_sha256 must be lists")
        return cls(
            expert_id=payload["expert_id"],
            expert_version=payload["expert_version"],
            domain=payload["domain"],
            corpus_id=payload["corpus_id"],
            frozen_at=payload["frozen_at"],
            scores=tuple(payload["scores"]),
            item_sha256=frozenset(payload["item_sha256"]),
            ood=ood,
            min_units=payload["min_units"],
        )


class CalibrationStore:
    """A directory of calibration files, keyed by (expert_id, domain) from file CONTENT."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self._items: dict[tuple[str, str], HumanNullCalibrator] = {}

    def load_all(self) -> list[str]:
        """(Re)load every *.json file; return the sorted names of rejected files."""
        self._items = {}
        rejected: set[str] = set()
        if not self.directory.is_dir():
            return []
        found: dict[tuple[str, str], list[tuple[str, HumanNullCalibrator]]] = {}
        for path in sorted(self.directory.glob("*.json")):
            try:
                cal = HumanNullCalibrator.load(path)
            except CalibrationError:
                rejected.add(path.name)
                continue
            found.setdefault((cal.expert_id, cal.domain), []).append((path.name, cal))
        for key, entries in found.items():
            if len(entries) == 1:
                self._items[key] = entries[0][1]
            else:  # ambiguous: refuse to guess which one is authoritative
                rejected.update(name for name, _ in entries)
        return sorted(rejected)

    def get(self, expert_id: str, domain: str) -> HumanNullCalibrator | None:
        return self._items.get((expert_id, domain))

    def __len__(self) -> int:
        return len(self._items)
