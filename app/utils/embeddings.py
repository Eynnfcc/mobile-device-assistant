"""Semantic search with sentence embeddings."""

from collections.abc import Callable

import numpy as np

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

Encoder = Callable[[list[str]], np.ndarray]


def load_encoder(model_name: str = EMBEDDING_MODEL) -> Encoder:
    """Load the model (downloaded on first use) and return a text-to-vectors function."""
    from sentence_transformers import SentenceTransformer  # slow import, so only when needed

    model = SentenceTransformer(model_name)
    return lambda texts: model.encode(texts, normalize_embeddings=True)


class EmbeddingIndex:
    def __init__(self, documents: list[str], encoder: Encoder):
        self._encoder = encoder
        self._vectors = encoder(documents)

    def rank(self, query: str) -> list[int]:
        """Indices of all documents by cosine similarity, best first."""
        # Vectors are unit length, so the dot product is the cosine similarity.
        similarities = self._vectors @ self._encoder([query])[0]
        return [int(i) for i in np.argsort(-similarities, kind="stable")]
