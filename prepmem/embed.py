"""Text embedders: Ollama (/api/embed) and an offline char-3gram hashing fallback."""
from __future__ import annotations

import hashlib
import logging
import math
import time

import numpy as np
import requests

from .llm import LLMError


class EmbedError(LLMError):
    """Embedding backend failure (infrastructure; aborts the run, see llm.is_infra_error)."""

log = logging.getLogger(__name__)


def cosine(a, b) -> float:
    """Cosine similarity; 0.0 if either vector has zero norm."""
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


class Embedder:
    """Base class with an in-memory cache keyed by text. Subclasses implement _embed_batch."""

    model_id: str = "abstract"

    def __init__(self):
        self._cache: dict[str, list[float]] = {}

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts (cached per text, order preserved)."""
        if isinstance(texts, str):
            texts = [texts]
        texts = [str(t) for t in texts]
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            vecs = self._embed_batch(missing)
            if len(vecs) != len(missing):
                raise EmbedError(f"embedder returned {len(vecs)} vectors for {len(missing)} texts")
            for t, v in zip(missing, vecs):
                self._cache[t] = [float(x) for x in v]
        return [list(self._cache[t]) for t in texts]

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]

    @staticmethod
    def cosine(a, b) -> float:
        return cosine(a, b)


class OllamaEmbedder(Embedder):
    """POST {base_url}/api/embed with {"model", "input": [texts]} -> "embeddings"."""

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "nomic-embed-text",
                 timeout: int = 120, max_attempts: int = 3, batch_size: int = 64):
        super().__init__()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.model_id = f"ollama:{model}"
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.batch_size = batch_size

    def _post(self, texts: list[str]) -> list[list[float]]:
        last_err = None
        for attempt in range(self.max_attempts):
            try:
                r = requests.post(f"{self.base_url}/api/embed",
                                  json={"model": self.model, "input": texts}, timeout=self.timeout)
                r.raise_for_status()
                embs = r.json().get("embeddings")
                if not isinstance(embs, list):
                    raise EmbedError("response has no 'embeddings' list")
                return embs
            except Exception as e:
                last_err = e
                log.warning("Ollama embed failed (attempt %d): %s", attempt + 1, e)
                if attempt + 1 < self.max_attempts:
                    time.sleep(2 * (attempt + 1))
        raise EmbedError(f"Ollama embed failed: {last_err}")

    def _embed_batch(self, texts):
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(self._post(texts[i:i + self.batch_size]))
        return out


class HashingEmbedder(Embedder):
    """Deterministic offline embedder: md5-hashed char 3-grams (padded, lowercased), L2-normalized."""

    def __init__(self, dim: int = 512):
        super().__init__()
        self.dim = int(dim)
        self.model_id = f"hashing:{self.dim}"

    def _vec(self, text: str) -> list[float]:
        t = " " + " ".join(text.lower().split()) + " "
        v = [0.0] * self.dim
        for i in range(max(0, len(t) - 2)):
            g = t[i:i + 3]
            h = hashlib.md5(g.encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if h[4] & 1 else -1.0
            v[idx] += sign
        n = math.sqrt(sum(x * x for x in v))
        if n > 0:
            v = [x / n for x in v]
        return v

    def _embed_batch(self, texts):
        return [self._vec(t) for t in texts]
