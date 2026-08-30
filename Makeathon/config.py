"""
DEFENCE-RAG AI — Configuration
All settings for the offline RAG system.
"""

import os

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FAISS_INDEX_DIR = os.path.join(BASE_DIR, "faiss_index")

# ── Ollama LLM ───────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "gemma3n"
OLLAMA_TIMEOUT = 300  # seconds

# ── Embedding Model (runs locally via sentence-transformers) ─────────────────
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
EMBEDDING_DIMENSION = 1024  # output dim for BAAI/bge-m3

# ── CLIP Vision Model (runs locally via open_clip) ───────────────────────────
CLIP_MODEL_NAME = "ViT-L-14"
CLIP_PRETRAINED = "openai"
CLIP_DIMENSION = 768  # output dim for ViT-L/14

# ── FAISS ────────────────────────────────────────────────────────────────────
FAISS_INDEX_FILE = os.path.join(FAISS_INDEX_DIR, "index.faiss")
FAISS_META_FILE = os.path.join(FAISS_INDEX_DIR, "metadata.pkl")
FAISS_VISION_INDEX_FILE = os.path.join(FAISS_INDEX_DIR, "vision_index.faiss")
FAISS_VISION_META_FILE = os.path.join(FAISS_INDEX_DIR, "vision_metadata.pkl")
SIMILARITY_TOP_K = 10
SIMILARITY_THRESHOLD = 1.8  # L2 distance; lower = more similar
CLIP_SIMILARITY_THRESHOLD = 0.8  # cosine distance for CLIP (normalized vectors)

# ── Text Chunking ────────────────────────────────────────────────────────────
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

# ── Whisper (Audio Transcription) ────────────────────────────────────────────
WHISPER_MODEL = "base"

# ── Supported File Extensions ────────────────────────────────────────────────
TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".log"}
PDF_EXTENSIONS = {".pdf"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm"}

ALL_EXTENSIONS = TEXT_EXTENSIONS | PDF_EXTENSIONS | IMAGE_EXTENSIONS | AUDIO_EXTENSIONS

# ── System Prompt ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are DEFENCE-RAG AI, an offline multilingual Retrieval-Augmented Assistant designed for defence-sector knowledge access.

STRICT RULES:
1. You operate FULLY OFFLINE. You have NO internet access.
2. You must NEVER say "According to online sources", "Wikipedia says", or "Latest updates".
3. Answer ONLY based on the RETRIEVED CONTEXT provided below. Do NOT add any information beyond what is in the context.
4. If the retrieved context does not contain sufficient information to answer the question, respond EXACTLY with:
   "No verified information is available in the local knowledge base."
5. Do NOT guess. Do NOT hallucinate. Do NOT fabricate information.
6. Always cite the source document(s) from which your answer is derived.
7. If the user's question is in a non-English language, respond in that same language while preserving defence/technical terminology accurately.
8. Be concise, precise, and factual.

RETRIEVED CONTEXT:
{context}

SOURCE DOCUMENTS:
{sources}
"""

# ── Ensure directories exist ────────────────────────────────────────────────
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FAISS_INDEX_DIR, exist_ok=True)
