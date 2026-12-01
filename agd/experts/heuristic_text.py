"""Experimental heuristic text expert.

Ported from the legacy ``modules/agd-text/main.py`` heuristics (logic unchanged). The raw score
is an uncalibrated combination of four weak stylometric signals and carries no evidential
weight until validated.
"""

from __future__ import annotations

import string
from typing import Literal

import numpy as np

from agd.core.evidence import ExpertOutput, Modality
from agd.experts.text_normalize import normalize_text

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def compute_entropy(text: str) -> float:
    words = text.lower().translate(_PUNCT_TABLE).split()
    if not words:
        return 0.0
    _, counts = np.unique(words, return_counts=True)
    probs = counts / len(words)
    return float(-np.sum(probs * np.log2(probs)))


def compute_burstiness(text: str) -> float:
    sentences = [s.strip() for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    if len(sentences) < 3:
        return 0.5
    lengths = [len(s.split()) for s in sentences]
    return float(np.std(lengths) / np.mean(lengths)) if np.mean(lengths) > 0 else 0.0


def compute_ngram_repetition(text: str, n: int = 2) -> float:
    words = text.lower().translate(_PUNCT_TABLE).split()
    if len(words) < n + 1:
        return 0.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return 1.0 - len(set(ngrams)) / max(len(ngrams), 1)


def compute_perplexity_proxy(text: str) -> float:
    """Perplexity proxy via word frequency rank distribution."""
    words = text.lower().translate(_PUNCT_TABLE).split()
    if len(words) < 10:
        return 0.5
    _, counts = np.unique(words, return_counts=True)
    sorted_counts = np.sort(counts)[::-1]
    if len(sorted_counts) < 2:
        return 0.5
    zipf_deviation = float(np.std(sorted_counts / np.arange(1, len(sorted_counts) + 1)))
    return float(min(max(zipf_deviation / 5.0, 0.0), 1.0))


def _clip01(x: float) -> float:
    return float(min(max(x, 0.0), 1.0))


class HeuristicTextExpert:
    expert_id = "heuristic-text"
    version = "0.1.0"
    modality = Modality.TEXT
    status: Literal["experimental", "validated"] = "experimental"

    def analyze(self, payload: bytes | str) -> ExpertOutput:
        raw = payload.decode("utf-8", errors="replace") if isinstance(payload, bytes) else payload
        text = normalize_text(raw)
        n_units = len(text.split())
        if n_units == 0:
            return ExpertOutput(
                expert_id=self.expert_id,
                expert_version=self.version,
                raw_score=0.0,
                n_units=0,
                embedding=[0.0, 0.0, 0.0, 0.0],
                features={
                    "burstiness_score": 0.0,
                    "entropy_score": 0.0,
                    "ngram_score": 0.0,
                    "perplexity_proxy": 0.0,
                },
            )

        cv = compute_burstiness(text)
        entropy = compute_entropy(text)
        ngram_rep = compute_ngram_repetition(text)
        perp_proxy = compute_perplexity_proxy(text)

        cv_score = _clip01(1.0 - cv / 0.6)
        entropy_score = _clip01(1.0 - entropy / 9.0)
        ngram_score = _clip01(ngram_rep * 2.5)
        perp_score = _clip01(perp_proxy)

        raw_score = _clip01(
            0.30 * cv_score + 0.30 * entropy_score + 0.25 * ngram_score + 0.15 * perp_score
        )
        return ExpertOutput(
            expert_id=self.expert_id,
            expert_version=self.version,
            raw_score=raw_score,
            n_units=n_units,
            embedding=[float(cv), float(entropy), float(ngram_rep), float(perp_proxy)],
            features={
                "burstiness_score": cv_score,
                "entropy_score": entropy_score,
                "ngram_score": ngram_score,
                "perplexity_proxy": perp_score,
            },
        )
