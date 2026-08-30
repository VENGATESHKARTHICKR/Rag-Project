"""
DEFENCE-RAG AI — Audio Loader
Transcribes audio files using OpenAI Whisper (offline).
"""

import os

import whisper

import config
from loaders.text_loader import Document


class AudioLoader:
    """Load audio files and transcribe using Whisper."""

    _model = None

    @classmethod
    def _load_model(cls):
        """Lazy-load the Whisper model."""
        if cls._model is None:
            print(f"[AudioLoader] Loading Whisper model: {config.WHISPER_MODEL}")
            cls._model = whisper.load_model(config.WHISPER_MODEL)
            print("[AudioLoader] Whisper model loaded.")

    @classmethod
    def load_file(cls, filepath: str) -> list[Document]:
        """Transcribe an audio file using Whisper.

        Args:
            filepath: Absolute path to the audio file.

        Returns:
            List of Document objects with transcript text.
        """
        ext = os.path.splitext(filepath)[1].lower()
        filename = os.path.basename(filepath)

        if ext not in config.AUDIO_EXTENSIONS:
            raise ValueError(f"Unsupported audio extension: {ext}")

        try:
            cls._load_model()

            print(f"[AudioLoader] Transcribing: {filename}")
            result = cls._model.transcribe(filepath, fp16=False)
            text = result.get("text", "").strip()
            language = result.get("language", "unknown")

            if not text:
                print(f"[AudioLoader] No speech detected in {filename}")
                return []

            print(f"[AudioLoader] Transcribed {filename} (language: {language})")

            return [Document(
                text=text,
                metadata={
                    "source": filename,
                    "filepath": filepath,
                    "type": "audio_transcript",
                    "detected_language": language,
                }
            )]

        except Exception as e:
            print(f"[AudioLoader] Error transcribing {filename}: {e}")
            return []
