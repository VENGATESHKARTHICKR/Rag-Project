"""
DEFENCE-RAG AI — CLIP Vision Embedding Model
Uses OpenCLIP ViT-L/14 for image and text embeddings in a shared visual-semantic space.
"""

import numpy as np
import open_clip
import torch
from PIL import Image

import config


class CLIPEmbeddingModel:
    """Wrapper around OpenCLIP ViT-L/14 for vision + text embeddings."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
            cls._instance._preprocess = None
            cls._instance._tokenizer = None
        return cls._instance

    def _load(self):
        if self._model is None:
            print(f"[CLIP] Loading model: {config.CLIP_MODEL_NAME}")
            self._model, _, self._preprocess = open_clip.create_model_and_transforms(
                config.CLIP_MODEL_NAME,
                pretrained=config.CLIP_PRETRAINED,
            )
            self._tokenizer = open_clip.get_tokenizer(config.CLIP_MODEL_NAME)
            self._model.eval()
            print("[CLIP] Model loaded.")

    def embed_images(self, image_paths: list[str]) -> np.ndarray:
        """Embed a list of images into CLIP vectors.

        Args:
            image_paths: List of absolute paths to image files.

        Returns:
            numpy array of shape (len(image_paths), CLIP_DIMENSION).
        """
        self._load()
        embeddings = []

        for path in image_paths:
            try:
                img = Image.open(path).convert("RGB")
                img_tensor = self._preprocess(img).unsqueeze(0)
                with torch.no_grad():
                    emb = self._model.encode_image(img_tensor)
                    emb = emb / emb.norm(dim=-1, keepdim=True)  # Normalize
                    embeddings.append(emb.squeeze(0).numpy())
            except Exception as e:
                print(f"[CLIP] Error embedding {path}: {e}")
                # Add zero vector as fallback
                embeddings.append(np.zeros(config.CLIP_DIMENSION, dtype=np.float32))

        return np.array(embeddings, dtype=np.float32)

    def embed_text(self, texts: list[str]) -> np.ndarray:
        """Embed text queries into CLIP's shared visual-semantic space.

        Args:
            texts: List of query strings.

        Returns:
            numpy array of shape (len(texts), CLIP_DIMENSION).
        """
        self._load()
        tokens = self._tokenizer(texts)
        with torch.no_grad():
            text_emb = self._model.encode_text(tokens)
            text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
        return text_emb.numpy().astype(np.float32)

    def embed_text_query(self, query: str) -> np.ndarray:
        """Embed a single text query for CLIP search."""
        return self.embed_text([query])


# Module-level convenience instance
clip_model = CLIPEmbeddingModel()
