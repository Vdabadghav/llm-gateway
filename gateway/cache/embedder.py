"""Embedding backends for the semantic cache.

`HashingEmbedder` is the default: a hashing-trick bag of character n-grams,
L2-normalised. It needs no model download, no GPU, and no network, which keeps
tests hermetic and the benchmark reproducible. It is genuinely weaker than a
trained sentence encoder at paraphrase detection, which is exactly why the
threshold is a tunable and why `SentenceTransformerEmbedder` exists for
production. See DESIGN.md "Semantic cache" for the measured tradeoff.
"""
from __future__ import annotations

import abc
import re

import numpy as np

_WORD_RE = re.compile(r"[a-z0-9']+")


class Embedder(abc.ABC):
    dim: int

    @abc.abstractmethod
    def encode(self, text: str) -> np.ndarray:
        ...

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.encode(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


class HashingEmbedder(Embedder):
    def __init__(self, dim: int = 384, char_ngrams: tuple[int, ...] = (3, 4)) -> None:
        self.dim = dim
        self._char_ngrams = char_ngrams

    def _features(self, text: str) -> list[str]:
        text = text.lower().strip()
        words = _WORD_RE.findall(text)
        feats: list[str] = list(words)
        # Word bigrams capture a little word order.
        feats += [f"{a}_{b}" for a, b in zip(words, words[1:])]
        # Character n-grams make the representation robust to typos and
        # inflection ("colour"/"color", "running"/"run").
        padded = f" {' '.join(words)} "
        for n in self._char_ngrams:
            feats += [padded[i : i + n] for i in range(max(0, len(padded) - n + 1))]
        return feats

    def encode(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for f in self._features(text):
            h = _stable_hash(f)
            idx = h % self.dim
            # Signed hashing keeps collisions from systematically inflating
            # similarity between unrelated strings.
            vec[idx] += 1.0 if (h >> 32) & 1 else -1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec


def _stable_hash(s: str) -> int:
    """PYTHONHASHSEED-independent hash; cache keys must survive a restart."""
    import hashlib

    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")


class SentenceTransformerEmbedder(Embedder):
    """Opt-in, used when GATEWAY_EMBEDDER=sentence-transformers.

    Imported lazily so the dependency stays optional.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, text: str) -> np.ndarray:
        v = self._model.encode([text], normalize_embeddings=True)[0]
        return np.asarray(v, dtype=np.float32)

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        return np.asarray(
            self._model.encode(texts, normalize_embeddings=True), dtype=np.float32
        )


def build_embedder(kind: str, dim: int) -> Embedder:
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder()
    return HashingEmbedder(dim=dim)
