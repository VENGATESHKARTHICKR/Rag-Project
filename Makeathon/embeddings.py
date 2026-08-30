"""
DEFENCE-RAG AI — Embedding Model Wrapper
Uses sentence-transformers for fully offline embedding generation.
"""

from sentence_transformers import SentenceTransformer
import numpy as np
import config


class EmbeddingModel:
    """Singleton wrapper around SentenceTransformer for embedding generation."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
        return cls._instance

    def _load(self):
        if self._model is None:
            print(f"[Embeddings] Loading model: {config.EMBEDDING_MODEL_NAME}")
            self._model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
            print("[Embeddings] Model loaded.")

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts into vectors.

        Args:
            texts: List of strings to embed.

        Returns:
            numpy array of shape (len(texts), EMBEDDING_DIMENSION).
        """
        self._load()
        embeddings = self._model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return np.array(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string.

        Args:
            query: The query text.

        Returns:
            numpy array of shape (1, EMBEDDING_DIMENSION).
        """
        return self.embed([query])


# Module-level convenience instance
embedding_model = EmbeddingModel()
