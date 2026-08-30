"""
DEFENCE-RAG AI — RAG Query Engine
Retrieves context from FAISS and generates answers via Ollama Gemma 3:12B.
Supports multilingual queries with language detection and translation.
"""

import json
import requests
from langdetect import detect, LangDetectException

import config
from vector_store import VectorStore, VisionStore, SearchResult


# ── Module-level stores (lazy init) ──────────────────────────────────────────
_store: VectorStore | None = None
_vision_store: VisionStore | None = None


def _get_store() -> VectorStore:
    """Get or create the text vector store singleton."""
    global _store
    if _store is None:
        _store = VectorStore()
    return _store


def _get_vision_store() -> VisionStore:
    """Get or create the vision store singleton."""
    global _vision_store
    if _vision_store is None:
        _vision_store = VisionStore()
    return _vision_store


def reload_store():
    """Force reload both stores from disk."""
    global _store, _vision_store
    _store = VectorStore()
    _vision_store = VisionStore()


# ── Ollama API Helpers ───────────────────────────────────────────────────────

def _ollama_generate(prompt: str, system: str = "", stream: bool = False) -> str:
    """Call Ollama's generate API.

    Args:
        prompt: The user prompt.
        system: System prompt.
        stream: Whether to stream (not used for translation).

    Returns:
        Generated text from Ollama.
    """
    url = f"{config.OLLAMA_BASE_URL}/api/generate"
    payload = {
        "model": config.OLLAMA_MODEL,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "top_p": 0.9,
            "num_predict": 2048,
        }
    }

    try:
        resp = requests.post(url, json=payload, timeout=config.OLLAMA_TIMEOUT)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        return "⚠️ Error: Cannot connect to Ollama. Make sure `ollama serve` is running."
    except Exception as e:
        return f"⚠️ Error communicating with Ollama: {e}"


def _ollama_stream(prompt: str, system: str = ""):
    """Stream response from Ollama's generate API.

    Yields:
        Token strings as they arrive.
    """
    url = f"{config.OLLAMA_BASE_URL}/api/generate"
    payload = {
        "model": config.OLLAMA_MODEL,
        "prompt": prompt,
        "system": system,
        "stream": True,
        "options": {
            "temperature": 0.1,
            "top_p": 0.9,
            "num_predict": 2048,
        }
    }

    try:
        resp = requests.post(url, json=payload, timeout=config.OLLAMA_TIMEOUT, stream=True)
        resp.raise_for_status()
        for line in resp.iter_lines():
            if line:
                data = json.loads(line)
                token = data.get("response", "")
                if token:
                    yield token
                if data.get("done", False):
                    break
    except requests.exceptions.ConnectionError:
        yield "⚠️ Error: Cannot connect to Ollama. Make sure `ollama serve` is running."
    except Exception as e:
        yield f"⚠️ Error: {e}"


# ── Language Detection & Translation ─────────────────────────────────────────

def detect_language(text: str) -> str:
    """Detect the language of a text.

    Returns:
        ISO 639-1 language code (e.g. 'en', 'hi', 'fr') or 'en' on failure.
    """
    try:
        return detect(text)
    except LangDetectException:
        return "en"


TRANSLATION_SYSTEM_PROMPT = (
    "You are a secure multilingual translation assistant for a Defence RAG system. "
    "Rules: "
    "1. Translate accurately and clearly. "
    "2. Preserve ALL technical, military, and defence terminology exactly. "
    "3. Do NOT summarize, explain, or add extra information. "
    "4. Do NOT change numbers, codes, names, or classifications. "
    "5. Output ONLY the translated text, nothing else."
)


def translate_to_english(text: str, source_lang: str) -> str:
    """Translate text to English using Ollama."""
    if source_lang == "en":
        return text

    prompt = (
        f"Translate the following text from {source_lang} to English.\n\n"
        f"Text: {text}"
    )
    return _ollama_generate(prompt, system=TRANSLATION_SYSTEM_PROMPT)


def translate_from_english(text: str, target_lang: str) -> str:
    """Translate English text to the target language using Ollama."""
    if target_lang == "en":
        return text

    prompt = (
        f"Translate the following English text to the language with ISO code '{target_lang}'.\n\n"
        f"Text: {text}"
    )
    return _ollama_generate(prompt, system=TRANSLATION_SYSTEM_PROMPT)


# ── Core RAG Query ───────────────────────────────────────────────────────────

def _format_context(results: list[SearchResult]) -> tuple[str, str]:
    """Format search results into context and sources strings.

    Returns:
        Tuple of (context_text, sources_text).
    """
    context_parts = []
    sources = set()

    for i, r in enumerate(results, 1):
        context_parts.append(f"[{i}] {r.text}")
        source_info = r.metadata.get("source", "Unknown")
        doc_type = r.metadata.get("type", "unknown")
        page = r.metadata.get("page", "")
        page_str = f" (page {page})" if page else ""
        sources.add(f"{source_info}{page_str} [{doc_type}]")

    context_text = "\n\n".join(context_parts)
    
    # Format sources with snippets for the user
    source_lines = []
    seen_sources = set()
    for r in results:
        source_info = r.metadata.get("source", "Unknown")
        page = r.metadata.get("page", "")
        page_str = f" (page {page})" if page else ""
        identifier = f"{source_info}{page_str}"
        
        # Add snippet (first 200 chars)
        snippet = r.text[:200].replace("\n", " ") + "..."
        
        if identifier not in seen_sources:
            source_lines.append(f"• **{identifier}**\n  > _{snippet}_")
            seen_sources.add(identifier)

    sources_text = "\n\n".join(source_lines)

    return context_text, sources_text


def query(user_query: str, stream: bool = False):
    """Process a RAG query end-to-end.

    Args:
        user_query: The user's question.
        stream: If True, yields tokens; if False, returns full response.

    Returns/Yields:
        If stream=False: tuple (response_text, sources_text)
        If stream=True: yields (token, sources_text_or_None) tuples
    """
    if not user_query.strip():
        no_query = "Please enter a question."
        return (no_query, "") if not stream else iter([(no_query, "")])

    store = _get_store()
    vision_store = _get_vision_store()

    total_count = store.count + vision_store.count
    if total_count == 0:
        no_data = (
            "⚠️ The knowledge base is empty. Please ingest documents first "
            "by uploading files or clicking 'Ingest Data Folder'."
        )
        return (no_data, "") if not stream else iter([(no_data, "")])

    # ── Step 1: Language detection ──
    user_lang = detect_language(user_query)
    search_query = user_query

    # ── Step 2: Translate to English if needed ──
    if user_lang != "en":
        search_query = translate_to_english(user_query, user_lang)

    # ── Step 3: Retrieve from BOTH indices ──
    text_results = store.search(search_query) if store.count > 0 else []
    
    # Search vision index (CLIP uses cosine sim: higher = better)
    vision_results = []
    if vision_store.count > 0:
        try:
            raw_vision = vision_store.search(search_query, top_k=5)
            # Filter by CLIP threshold (cosine sim, higher = more relevant)
            vision_results = [r for r in raw_vision if r.score > config.CLIP_SIMILARITY_THRESHOLD]
        except Exception as e:
            print(f"[RAG] Vision search error: {e}")

    # Combine: text results first, then vision results
    results = text_results + vision_results

    # ── Step 4: Relevance gate (check text results) ──
    text_relevant = text_results and text_results[0].score <= config.SIMILARITY_THRESHOLD
    vision_relevant = len(vision_results) > 0

    if not text_relevant and not vision_relevant:
        no_info = "No verified information is available in the local knowledge base."
        if user_lang != "en":
            no_info = translate_from_english(no_info, user_lang)
        return (no_info, "") if not stream else iter([(no_info, "")])
    # ── Step 5: Build context ──
    context_text, sources_text = _format_context(results)

    system_prompt = config.SYSTEM_PROMPT.format(
        context=context_text,
        sources=sources_text,
    )

    # ── Step 6: Generate answer ──
    if stream:
        return _stream_response(user_query, system_prompt, sources_text, user_lang)
    else:
        response = _ollama_generate(user_query, system=system_prompt)
        if user_lang != "en":
            response = translate_from_english(response, user_lang)
        full_response = response + f"\n\n---\n📄 **Sources:**\n{sources_text}"
        return full_response, sources_text


def _stream_response(user_query: str, system_prompt: str, sources_text: str, user_lang: str):
    """Generator that streams the RAG response token by token.

    Yields:
        Accumulated response text at each step.
    """
    accumulated = ""
    for token in _ollama_stream(user_query, system=system_prompt):
        accumulated += token
        yield accumulated

    # Append sources at the end
    if user_lang != "en":
        accumulated = translate_from_english(accumulated, user_lang)

    accumulated += f"\n\n---\n📄 **Sources:**\n{sources_text}"
    yield accumulated
