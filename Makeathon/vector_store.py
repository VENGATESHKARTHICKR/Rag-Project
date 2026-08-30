"""
DEFENCE-RAG AI — FAISS Vector Store Manager
Creates, saves, loads, and queries a FAISS index with metadata.
"""

import os
import pickle
from dataclasses import dataclass, field

import faiss
import numpy as np

import config
from embeddings import embedding_model


@dataclass
class SearchResult:
    """A single search result with text, metadata, and similarity score."""
    text: str
    metadata: dict
    score: float  # L2 distance (lower = more similar)


class VectorStore:
    """Manages a FAISS index with parallel metadata storage."""

    def __init__(self):
        self.index: faiss.IndexFlatL2 | None = None
        self.documents: list[dict] = []  # parallel list: {text, metadata}
        self._load_or_create()

    def _load_or_create(self):
        """Load existing index from disk, or create a new one."""
        if os.path.exists(config.FAISS_INDEX_FILE) and os.path.exists(config.FAISS_META_FILE):
            print("[VectorStore] Loading existing FAISS index...")
            self.index = faiss.read_index(config.FAISS_INDEX_FILE)
            
            # Check for dimension mismatch (e.g. switching from 384 -> 1024)
            if self.index.d != config.EMBEDDING_DIMENSION:
                print(f"[VectorStore] Dimension mismatch! Index is {self.index.d}, but config is {config.EMBEDDING_DIMENSION}.")
                print("[VectorStore] Recreating index for new model...")
                self.index = faiss.IndexFlatL2(config.EMBEDDING_DIMENSION)
                self.documents = []
            else:
                with open(config.FAISS_META_FILE, "rb") as f:
                    self.documents = pickle.load(f)
                print(f"[VectorStore] Loaded {self.index.ntotal} vectors.")
        else:
            print("[VectorStore] Creating new FAISS index.")
            self.index = faiss.IndexFlatL2(config.EMBEDDING_DIMENSION)
            self.documents = []

    def add(self, texts: list[str], metadatas: list[dict]):
        """Add texts and their metadata to the index.

        Args:
            texts: List of text strings to embed and store.
            metadatas: Parallel list of metadata dicts.
        """
        if not texts:
            return

        embeddings = embedding_model.embed(texts)
        self.index.add(embeddings)

        for text, meta in zip(texts, metadatas):
            self.documents.append({"text": text, "metadata": meta})

        print(f"[VectorStore] Added {len(texts)} chunks. Total: {self.index.ntotal}")

    def save(self):
        """Persist the FAISS index and metadata to disk."""
        os.makedirs(config.FAISS_INDEX_DIR, exist_ok=True)
        faiss.write_index(self.index, config.FAISS_INDEX_FILE)
        with open(config.FAISS_META_FILE, "wb") as f:
            pickle.dump(self.documents, f)
        print(f"[VectorStore] Saved index ({self.index.ntotal} vectors) to disk.")

    def search(self, query: str, top_k: int = None) -> list[SearchResult]:
        """Search for the most similar documents to a query.

        Args:
            query: The search query string.
            top_k: Number of results to return (default from config).

        Returns:
            List of SearchResult objects sorted by similarity.
        """
        if self.index.ntotal == 0:
            return []

        top_k = top_k or config.SIMILARITY_TOP_K
        top_k = min(top_k, self.index.ntotal)

        query_vec = embedding_model.embed_query(query)
        distances, indices = self.index.search(query_vec, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            doc = self.documents[idx]
            results.append(SearchResult(
                text=doc["text"],
                metadata=doc["metadata"],
                score=float(dist),
            ))

        return results

    def clear(self):
        """Clear the entire index and metadata."""
        self.index = faiss.IndexFlatL2(config.EMBEDDING_DIMENSION)
        self.documents = []
        self.save()
        print("[VectorStore] Index cleared.")

    @property
    def count(self) -> int:
        """Return the number of vectors in the index."""
        return self.index.ntotal if self.index else 0


class VisionStore:
    """Manages a separate FAISS index for CLIP image embeddings."""

    def __init__(self):
        self.index: faiss.IndexFlatIP | None = None  # Inner product for cosine sim
        self.documents: list[dict] = []  # {image_path, metadata}
        self._load_or_create()

    def _load_or_create(self):
        """Load existing vision index from disk, or create a new one."""
        if os.path.exists(config.FAISS_VISION_INDEX_FILE) and os.path.exists(config.FAISS_VISION_META_FILE):
            print("[VisionStore] Loading existing CLIP index...")
            self.index = faiss.read_index(config.FAISS_VISION_INDEX_FILE)

            if self.index.d != config.CLIP_DIMENSION:
                print(f"[VisionStore] Dimension mismatch! Recreating...")
                self.index = faiss.IndexFlatIP(config.CLIP_DIMENSION)
                self.documents = []
            else:
                with open(config.FAISS_VISION_META_FILE, "rb") as f:
                    self.documents = pickle.load(f)
                print(f"[VisionStore] Loaded {self.index.ntotal} image vectors.")
        else:
            print("[VisionStore] Creating new CLIP index.")
            self.index = faiss.IndexFlatIP(config.CLIP_DIMENSION)
            self.documents = []

    def add_images(self, image_paths: list[str], metadatas: list[dict]):
        """Embed images via CLIP and add to the vision index."""
        if not image_paths:
            return

        from clip_embeddings import clip_model
        embeddings = clip_model.embed_images(image_paths)
        self.index.add(embeddings)

        for path, meta in zip(image_paths, metadatas):
            self.documents.append({"image_path": path, "metadata": meta})

        print(f"[VisionStore] Added {len(image_paths)} images. Total: {self.index.ntotal}")

    def save(self):
        """Persist the vision index and metadata to disk."""
        os.makedirs(config.FAISS_INDEX_DIR, exist_ok=True)
        faiss.write_index(self.index, config.FAISS_VISION_INDEX_FILE)
        with open(config.FAISS_VISION_META_FILE, "wb") as f:
            pickle.dump(self.documents, f)
        print(f"[VisionStore] Saved vision index ({self.index.ntotal} vectors) to disk.")

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Search for images most similar to a text query using CLIP.

        Args:
            query: The text search query.
            top_k: Number of results to return.

        Returns:
            List of SearchResult objects (text=image_path, score=cosine sim).
        """
        if self.index.ntotal == 0:
            return []

        top_k = min(top_k, self.index.ntotal)

        from clip_embeddings import clip_model
        query_vec = clip_model.embed_text_query(query)
        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            doc = self.documents[idx]
            results.append(SearchResult(
                text=f"[Image: {os.path.basename(doc['image_path'])}]",
                metadata=doc["metadata"],
                score=float(score),  # cosine similarity (higher = better)
            ))

        return results

    def clear(self):
        """Clear the vision index."""
        self.index = faiss.IndexFlatIP(config.CLIP_DIMENSION)
        self.documents = []
        self.save()
        print("[VisionStore] Vision index cleared.")

    @property
    def count(self) -> int:
        return self.index.ntotal if self.index else 0
