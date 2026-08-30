"""
DEFENCE-RAG AI — Gradio Web Interface
Offline multilingual RAG assistant for defence-sector knowledge access.
"""

import os
import tempfile
import shutil

import gradio as gr

import config
from vector_store import VectorStore, VisionStore
from ingest import ingest_files, ingest_directory, scan_directory
from rag_engine import query, reload_store


# ── Custom CSS for defence-themed dark UI ────────────────────────────────────
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif !important; }

.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
    background: #0a0f1a !important;
}

.main-header {
    text-align: center;
    padding: 20px;
    background: linear-gradient(135deg, #0d1b2a 0%, #1b2a3d 50%, #243b53 100%);
    border-radius: 12px;
    border: 1px solid #2d4a3e;
    margin-bottom: 16px;
}

.main-header h1 {
    color: #4ade80 !important;
    font-size: 28px !important;
    font-weight: 700 !important;
    margin: 0 !important;
    letter-spacing: 1px;
    text-shadow: 0 0 20px rgba(74, 222, 128, 0.3);
}

.main-header p {
    color: #94a3b8 !important;
    font-size: 14px !important;
    margin: 8px 0 0 0 !important;
}

.status-badge {
    background: linear-gradient(135deg, #0d2818, #1a3a2a) !important;
    border: 1px solid #2d6a4f !important;
    border-radius: 8px !important;
    padding: 12px !important;
    color: #4ade80 !important;
    font-size: 13px !important;
    text-align: center;
}

footer { display: none !important; }
"""

# ── State ────────────────────────────────────────────────────────────────────
store = VectorStore()
vision_store = VisionStore()


def get_status() -> str:
    """Return current system status string."""
    text_count = store.count
    vision_count = vision_store.count
    ollama_status = "🟢 Ready" if _check_ollama() else "🔴 Offline"
    return (
        f"🛡️ DEFENCE-RAG AI  |  "
        f"📊 Text: {text_count} chunks  |  "
        f"🖼️ Images: {vision_count} vectors  |  "
        f"🤖 Ollama ({config.OLLAMA_MODEL}): {ollama_status}  |  "
        f"🔒 Fully Offline"
    )


def _check_ollama() -> bool:
    """Check if Ollama is reachable."""
    import requests
    try:
        r = requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


# ── Chat Handler ─────────────────────────────────────────────────────────────

def chat_respond(message: str, history: list):
    """Handle a chat message and stream the response.

    Args:
        message: The user's message.
        history: Gradio chat history.

    Yields:
        Accumulated response text for streaming.
    """
    if not message.strip():
        yield "Please enter a question."
        return

    # Stream the response
    for accumulated_text in query(message, stream=True):
        yield accumulated_text


# ── File Upload Handler ──────────────────────────────────────────────────────

def handle_upload(files) -> str:
    """Ingest uploaded files into the knowledge base.

    Args:
        files: List of uploaded file paths from Gradio.

    Returns:
        Status message.
    """
    if not files:
        return "⚠️ No files selected."

    file_paths = []
    for f in files:
        # Gradio gives temp paths; copy to data dir for persistence
        fname = os.path.basename(f)
        dest = os.path.join(config.DATA_DIR, fname)
        shutil.copy2(f, dest)
        file_paths.append(dest)

    try:
        count = ingest_files(file_paths, store, vision_store)
        reload_store()
        return f"✅ Ingested {count} chunks from {len(file_paths)} file(s)."
    except Exception as e:
        return f"❌ Error during ingestion: {e}"


def handle_ingest_folder() -> str:
    """Ingest all files from the data/ directory."""
    try:
        files = scan_directory(config.DATA_DIR)
        if not files:
            return f"⚠️ No supported files found in {config.DATA_DIR}"

        # Clear and re-ingest both indices
        store.clear()
        vision_store.clear()
        count = ingest_directory(config.DATA_DIR, store, vision_store)
        reload_store()
        return f"✅ Re-ingested {count} chunks from {len(files)} file(s) in data/ folder."
    except Exception as e:
        return f"❌ Error: {e}"


def handle_clear_kb() -> str:
    """Clear the entire knowledge base (text + vision)."""
    store.clear()
    vision_store.clear()
    reload_store()
    return "🗑️ Knowledge base cleared (text + vision)."


# ── Build Gradio App ─────────────────────────────────────────────────────────

def create_app() -> gr.Blocks:
    """Build and return the Gradio Blocks app."""

    with gr.Blocks(title="DEFENCE-RAG AI") as app:

        # ── Header ──
        gr.HTML("""
            <div class="main-header">
                <h1>🛡️ DEFENCE-RAG AI</h1>
                <p>Offline Multilingual Retrieval-Augmented Assistant • FAISS + Ollama Gemma 3:12B</p>
                <p style="font-size: 12px; color: #64748b; margin-top: 4px;">
                    Text • PDF • Image OCR • Audio Transcripts • Multilingual Support
                </p>
            </div>
        """)

        # ── Status Bar ──
        status_display = gr.Markdown(
            value=get_status(),
            elem_classes=["status-badge"],
        )

        with gr.Row():
            # ── Left Column: Chat ──
            with gr.Column(scale=3):
                gr.Markdown("Ask questions about your defence knowledge base. Answers are grounded **ONLY** in retrieved documents.")
                chatbot = gr.Chatbot(
                    label="DEFENCE-RAG AI Chat",
                    height=500,
                )
                with gr.Row():
                    msg_input = gr.Textbox(
                        placeholder="Type your question here... (supports any language)",
                        lines=1,
                        max_lines=3,
                        scale=4,
                        show_label=False,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)

                with gr.Row():
                    gr.Examples(
                        examples=[
                            "Summarize the key findings from the uploaded reports.",
                            "What are the operational capabilities described in the documents?",
                            "List any personnel or units mentioned in the intelligence notes.",
                        ],
                        inputs=msg_input,
                    )

                def user_message(message, history):
                    """Add user message to chat and clear input."""
                    if not message.strip():
                        return "", history
                    history = history + [{"role": "user", "content": message}]
                    return "", history

                def bot_response(history):
                    """Stream bot response."""
                    if not history:
                        return history
                    last_msg = history[-1]
                    # Handle both dict format {"role":..,"content":..} and tuple format (user, bot)
                    if isinstance(last_msg, dict):
                        user_msg = last_msg.get("content", "")
                    elif isinstance(last_msg, (list, tuple)):
                        user_msg = last_msg[0] if last_msg else ""
                    else:
                        user_msg = str(last_msg)
                    # Ensure it's a string
                    if isinstance(user_msg, list):
                        user_msg = " ".join(str(x) for x in user_msg)
                    user_msg = str(user_msg)
                    history = history + [{"role": "assistant", "content": ""}]
                    for accumulated_text in query(user_msg, stream=True):
                        history[-1]["content"] = accumulated_text
                        yield history

                send_btn.click(
                    fn=user_message,
                    inputs=[msg_input, chatbot],
                    outputs=[msg_input, chatbot],
                ).then(
                    fn=bot_response,
                    inputs=[chatbot],
                    outputs=[chatbot],
                )

                msg_input.submit(
                    fn=user_message,
                    inputs=[msg_input, chatbot],
                    outputs=[msg_input, chatbot],
                ).then(
                    fn=bot_response,
                    inputs=[chatbot],
                    outputs=[chatbot],
                )

            # ── Right Column: Controls ──
            with gr.Column(scale=1, min_width=300):
                gr.Markdown("### 📁 Document Ingestion")

                upload_btn = gr.File(
                    label="Upload Files",
                    file_count="multiple",
                    file_types=[
                        ".txt", ".md", ".csv", ".log", ".pdf",
                        ".png", ".jpg", ".jpeg", ".bmp", ".tiff",
                        ".mp3", ".wav", ".m4a", ".ogg", ".flac",
                    ],
                    type="filepath",
                )
                upload_status = gr.Textbox(
                    label="Upload Status",
                    interactive=False,
                    lines=2,
                )

                upload_btn.change(
                    fn=handle_upload,
                    inputs=[upload_btn],
                    outputs=[upload_status],
                ).then(
                    fn=get_status,
                    outputs=[status_display],
                )

                gr.Markdown("---")

                ingest_btn = gr.Button(
                    "📂 Ingest Data Folder",
                    variant="primary",
                    size="lg",
                )
                ingest_status = gr.Textbox(
                    label="Ingest Status",
                    interactive=False,
                    lines=2,
                )

                ingest_btn.click(
                    fn=handle_ingest_folder,
                    outputs=[ingest_status],
                ).then(
                    fn=get_status,
                    outputs=[status_display],
                )

                gr.Markdown("---")

                clear_btn = gr.Button(
                    "🗑️ Clear Knowledge Base",
                    variant="stop",
                    size="sm",
                )
                clear_btn.click(
                    fn=handle_clear_kb,
                    outputs=[ingest_status],
                ).then(
                    fn=get_status,
                    outputs=[status_display],
                )

                gr.Markdown("---")

                refresh_btn = gr.Button("🔄 Refresh Status", size="sm")
                refresh_btn.click(
                    fn=get_status,
                    outputs=[status_display],
                )

                gr.Markdown(
                    """
                    ### ℹ️ System Info
                    - **LLM**: Ollama (gemma3n)
                    - **Text Embeddings**: BAAI/bge-m3
                    - **Vision Embeddings**: CLIP ViT-L/14
                    - **Vector DB**: FAISS (dual-index)
                    - **Audio**: Whisper (offline)
                    - **OCR**: Tesseract
                    - **Mode**: 🔒 Fully Offline
                    """,
                    elem_classes=["status-badge"],
                )

    return app


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("[DEFENCE-RAG AI] Starting server...")
    print(f"[DEFENCE-RAG AI] Data directory: {config.DATA_DIR}")
    print(f"[DEFENCE-RAG AI] FAISS index: {config.FAISS_INDEX_DIR}")
    print(f"[DEFENCE-RAG AI] Ollama model: {config.OLLAMA_MODEL}")
    print()

    app = create_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
        css=CUSTOM_CSS,
    )
