"""Embedding model wrapper.

PLAN.md section 10:
- Embedder.encode(texts) -> np.ndarray[float32], L2-normalized
- model_id and model_version exposed as properties
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class Embedder:
    """Sentence-transformers based embedding model.

    Wraps a sentence-transformers model with L2 normalization
    and model versioning for the embedding table.
    """

    def __init__(
        self,
        model_id: str = "BAAI/bge-small-en-v1.5",
        normalize: bool = True,
    ):
        self._model_id = model_id
        self._normalize = normalize
        self._model: Any = None
        self._model_version: str = ""

    def _load(self) -> None:
        """Lazily load the model."""
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_id)
            # Build version string from library version + model name hash
            import sentence_transformers
            lib_version = getattr(sentence_transformers, "__version__", "unknown")
            model_hash = hashlib.md5(self._model_id.encode()).hexdigest()[:8]
            self._model_version = f"{lib_version}_{model_hash}"
        except ImportError:
            logger.warning("sentence-transformers not available; using stub embedder")
            self._model = None
            self._model_version = "stub_v0"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_version(self) -> str:
        self._load()
        return self._model_version

    @property
    def dim(self) -> int:
        """Return embedding dimensionality."""
        self._load()
        if self._model is not None:
            return self._model.get_sentence_embedding_dimension()
        return 384  # default for small models

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 vectors.

        Args:
            texts: List of text strings to encode.

        Returns:
            np.ndarray of shape (len(texts), dim), float32, L2-normalized.
        """
        self._load()

        if self._model is not None:
            vecs = self._model.encode(
                texts,
                normalize_embeddings=self._normalize,
                show_progress_bar=False,
            )
            return np.array(vecs, dtype=np.float32)
        else:
            # Stub: deterministic pseudo-embeddings for testing
            return self._stub_encode(texts)

    def encode_single(self, text: str) -> np.ndarray:
        """Encode a single text string."""
        return self.encode([text])[0]

    def _stub_encode(self, texts: list[str]) -> np.ndarray:
        """Deterministic stub embeddings for testing."""
        dim = 384
        vecs = []
        for text in texts:
            # Use hash for deterministic embeddings
            h = hashlib.sha256(text.encode()).digest()
            vec = np.frombuffer(h * (dim // 32 + 1), dtype=np.float32)[:dim]
            if self._normalize:
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
            vecs.append(vec)
        return np.array(vecs, dtype=np.float32)


class StubEmbedder(Embedder):
    """Stub embedder that doesn't load any model — for testing."""

    def __init__(self, dim: int = 384):
        super().__init__(model_id="stub", normalize=True)
        self._dim = dim
        self._model_version = "stub_v0"

    @property
    def dim(self) -> int:
        return self._dim

    def _load(self) -> None:
        pass  # Don't load anything

    def encode(self, texts: list[str]) -> np.ndarray:
        return self._stub_encode(texts)
