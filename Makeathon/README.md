# 🛡️ DEFENCE-RAG AI

**Offline Multilingual Retrieval-Augmented Assistant for Defence-Sector Knowledge Access**

Built with FAISS + Ollama Gemma 3:12B + Whisper + Tesseract OCR

---

## Prerequisites

1. **Python 3.10+**
2. **Ollama** — [install](https://ollama.ai/) and pull the model:
   ```bash
   ollama pull gemma3:12b
   ollama serve
   ```
3. **Tesseract OCR** — [Windows installer](https://github.com/UB-Mannheim/tesseract/wiki)
4. **FFmpeg** — [Download](https://ffmpeg.org/download.html) (required for Whisper audio)

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Add documents to the `data/` folder

Supported formats:
- **Text**: `.txt`, `.md`, `.csv`, `.log`
- **PDF**: `.pdf`
- **Images** (OCR): `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tiff`
- **Audio** (Whisper): `.mp3`, `.wav`, `.m4a`, `.ogg`, `.flac`

### 2. Ingest documents

```bash
python ingest.py
```

### 3. Launch the web UI

```bash
python app.py
```

Open `http://localhost:7860` in your browser.

### 4. Ask questions

Type your question in any language. The system will:
- Detect the language
- Retrieve relevant context from FAISS
- Generate a grounded answer via Gemma 3:12B
- Respond in your language with source citations

## Architecture

```
User Query → Language Detection → Translation (if needed)
  → FAISS Retrieval → Relevance Gate → Ollama Gemma 3:12B
  → Response Translation → Source Citations → User
```

## Key Constraints

- **100% Offline** — No internet access required
- **No Hallucination** — Answers only from retrieved context
- **Retrieval-First** — If context is insufficient, returns "No verified information available"
- **Multimodal** — Text, PDF, OCR images, audio transcripts all treated as valid evidence
