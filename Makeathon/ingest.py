"""
DEFENCE-RAG AI — Ingestion Orchestrator
Scans files, routes to the correct loader, chunks text, and stores in FAISS.
"""

import os
import sys

from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from loaders.text_loader import TextLoader, Document
from loaders.image_loader import ImageLoader
from loaders.audio_loader import AudioLoader
from vector_store import VectorStore, VisionStore


def get_loader(ext: str):
    """Return the appropriate loader for a file extension."""
    if ext in config.TEXT_EXTENSIONS or ext in config.PDF_EXTENSIONS:
        return TextLoader
    elif ext in config.IMAGE_EXTENSIONS:
        return ImageLoader
    elif ext in config.AUDIO_EXTENSIONS:
        return AudioLoader
    return None


def load_documents(file_paths: list[str]) -> list[Document]:
    """Load documents from a list of file paths.

    Args:
        file_paths: List of absolute file paths.

    Returns:
        List of Document objects.
    """
    all_docs = []

    for filepath in file_paths:
        ext = os.path.splitext(filepath)[1].lower()
        loader = get_loader(ext)

        if loader is None:
            print(f"[Ingest] Skipping unsupported file: {filepath}")
            continue

        try:
            docs = loader.load_file(filepath)
            all_docs.extend(docs)
            print(f"[Ingest] Loaded {len(docs)} document(s) from: {os.path.basename(filepath)}")
        except Exception as e:
            print(f"[Ingest] Error loading {filepath}: {e}")

    return all_docs


def chunk_documents(documents: list[Document]) -> tuple[list[str], list[dict]]:
    """Split documents into chunks for embedding.

    Args:
        documents: List of Document objects.

    Returns:
        Tuple of (texts, metadatas) lists.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    texts = []
    metadatas = []

    for doc in documents:
        chunks = splitter.split_text(doc.text)
        for i, chunk in enumerate(chunks):
            texts.append(chunk)
            meta = dict(doc.metadata)
            meta["chunk_index"] = i
            meta["total_chunks"] = len(chunks)
            metadatas.append(meta)

    return texts, metadatas


def scan_directory(directory: str) -> list[str]:
    """Recursively find all supported files in a directory.

    Args:
        directory: Path to directory to scan.

    Returns:
        List of absolute file paths.
    """
    file_paths = []
    for root, _, files in os.walk(directory):
        for fname in sorted(files):
            ext = os.path.splitext(fname)[1].lower()
            if ext in config.ALL_EXTENSIONS:
                file_paths.append(os.path.join(root, fname))
    return file_paths


def ingest_files(file_paths: list[str], store: VectorStore = None, vision_store: VisionStore = None) -> int:
    """Full ingestion pipeline: load → chunk → embed → store.

    Args:
        file_paths: List of file paths to ingest.
        store: Optional existing VectorStore (creates new if None).
        vision_store: Optional VisionStore for CLIP image embeddings.

    Returns:
        Number of chunks ingested.
    """
    if not file_paths:
        print("[Ingest] No files to ingest.")
        return 0

    if store is None:
        store = VectorStore()

    # ── Separate image files for CLIP processing ──
    image_files = [f for f in file_paths if os.path.splitext(f)[1].lower() in config.IMAGE_EXTENSIONS]

    # Load (all files including images → OCR text)
    print(f"\n[Ingest] Loading {len(file_paths)} file(s)...")
    documents = load_documents(file_paths)
    print(f"[Ingest] Loaded {len(documents)} document(s) total.")

    if not documents:
        print("[Ingest] No content extracted from files.")
        return 0

    # Chunk
    texts, metadatas = chunk_documents(documents)
    print(f"[Ingest] Split into {len(texts)} chunks.")

    # Embed & Store (text index via bge-m3)
    store.add(texts, metadatas)
    store.save()

    print(f"[Ingest] ✅ Text ingestion complete! {len(texts)} chunks stored in FAISS.")

    # ── CLIP vision index for images ──
    if image_files:
        if vision_store is None:
            vision_store = VisionStore()
        print(f"[Ingest] Embedding {len(image_files)} image(s) via CLIP...")
        img_metadatas = [
            {"source": os.path.basename(f), "type": "image", "path": f}
            for f in image_files
        ]
        vision_store.add_images(image_files, img_metadatas)
        vision_store.save()
        print(f"[Ingest] ✅ Vision ingestion complete! {len(image_files)} images in CLIP index.")

    print()
    return len(texts)


def ingest_directory(directory: str = None, store: VectorStore = None, vision_store: VisionStore = None) -> int:
    """Ingest all supported files from a directory.

    Args:
        directory: Path to scan (defaults to config.DATA_DIR).
        store: Optional existing VectorStore.
        vision_store: Optional VisionStore for CLIP.

    Returns:
        Number of chunks ingested.
    """
    directory = directory or config.DATA_DIR
    print(f"[Ingest] Scanning directory: {directory}")
    file_paths = scan_directory(directory)
    print(f"[Ingest] Found {len(file_paths)} supported file(s).")
    return ingest_files(file_paths, store, vision_store)


# ── CLI entry point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    target_dir = sys.argv[1] if len(sys.argv) > 1 else config.DATA_DIR
    ingest_directory(target_dir)
