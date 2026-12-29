"""Text embedding utilities.

The default :class:`HashingTextEmbedder` is a deterministic, dependency-free
feature-hashing embedder so that unit tests, CI and offline demos never download
model weights or call an external inference service. Production deployments
should implement :class:`Embedder` with the company's real embedding model
(for example a Chinese semantic model or a multimodal model that also encodes
material images) and inject it into the service.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from typing import Protocol, Sequence

_ASCII_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_CJK_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")


class Embedder(Protocol):
    """Port for text-to-vector embedding models."""

    @property
    def dimension(self) -> int: ...

    def embed(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]: ...


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity clamped to [-1, 1]; zero vectors yield 0.0."""

    if len(left) != len(right):
        raise ValueError(f"vector dimension mismatch: {len(left)} != {len(right)}")
    dot = 0.0
    left_norm_sq = 0.0
    right_norm_sq = 0.0
    for a, b in zip(left, right, strict=True):
        a = float(a)
        b = float(b)
        dot += a * b
        left_norm_sq += a * a
        right_norm_sq += b * b
    if left_norm_sq == 0.0 or right_norm_sq == 0.0:
        return 0.0
    value = dot / math.sqrt(left_norm_sq * right_norm_sq)
    return max(-1.0, min(1.0, value))


def extract_lexical_tokens(text: str) -> tuple[str, ...]:
    """Extract ASCII words/numbers, CJK unigrams and CJK bigrams for lexical matching."""

    normalized = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = list(_ASCII_TOKEN.findall(normalized))
    for run in _CJK_RUN.findall(normalized):
        tokens.extend(f"c1:{ch}" for ch in run)
        tokens.extend(f"c2:{run[i : i + 2]}" for i in range(len(run) - 1))
    return tuple(tokens)


class HashingTextEmbedder:
    """Deterministic feature-hashing embedder for Chinese/English material descriptions.

    Features are ASCII alphanumeric tokens plus CJK character unigrams and bigrams.
    Each feature is hashed with BLAKE2b to a signed bucket with sub-linear term
    frequency weighting and the resulting vector is L2-normalized.
    """

    def __init__(self, dimension: int = 256) -> None:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 8:
            raise ValueError("dimension must be an integer >= 8")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, text: str) -> list[float]:
        normalized = self._normalize(text)
        counts = self._features(normalized)
        if not counts:
            raise ValueError("text must contain at least one ASCII or CJK token")
        vector = [0.0] * self._dimension
        for feature, count in counts.items():
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            index = (value >> 1) % self._dimension
            sign = 1.0 if value & 1 else -1.0
            vector[index] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(component * component for component in vector))
        if norm == 0.0:  # pragma: no cover - would require pathological hash collisions
            raise ValueError("failed to build a non-zero embedding")
        return [component / norm for component in vector]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]

    @staticmethod
    def _normalize(text: str) -> str:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must not be blank")
        return unicodedata.normalize("NFKC", text).lower()

    @staticmethod
    def _features(normalized: str) -> Counter[str]:
        counts: Counter[str] = Counter()
        for token in _ASCII_TOKEN.findall(normalized):
            counts[f"t:{token}"] += 1
        for run in _CJK_RUN.findall(normalized):
            for ch in run:
                counts[f"c1:{ch}"] += 1
            for i in range(len(run) - 1):
                counts[f"c2:{run[i : i + 2]}"] += 1
        return counts