"""
DEFENCE-RAG AI — Text & PDF Loader
Loads .txt, .md, .csv, .log, and .pdf files.
"""

import os
from dataclasses import dataclass, field

import fitz  # PyMuPDF

import config


@dataclass
class Document:
    """A loaded document chunk with text and metadata."""
    text: str
    metadata: dict = field(default_factory=dict)


class TextLoader:
    """Load text-based files and PDFs into Document objects."""

    @staticmethod
    def load_file(filepath: str) -> list[Document]:
        """Load a single file and return a list of Documents.

        Args:
            filepath: Absolute path to the file.

        Returns:
            List of Document objects.
        """
        ext = os.path.splitext(filepath)[1].lower()
        filename = os.path.basename(filepath)

        if ext in config.PDF_EXTENSIONS:
            return TextLoader._load_pdf(filepath, filename)
        elif ext in config.TEXT_EXTENSIONS:
            return TextLoader._load_text(filepath, filename)
        else:
            raise ValueError(f"Unsupported text file extension: {ext}")

    @staticmethod
    def _load_text(filepath: str, filename: str) -> list[Document]:
        """Load a plain text file."""
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read().strip()

        if not text:
            return []

        return [Document(
            text=text,
            metadata={
                "source": filename,
                "filepath": filepath,
                "type": "text",
            }
        )]

    @staticmethod
    def _load_pdf(filepath: str, filename: str) -> list[Document]:
        """Load a PDF file, extracting text page by page."""
        documents = []
        try:
            doc = fitz.open(filepath)
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text().strip()
                if text:
                    documents.append(Document(
                        text=text,
                        metadata={
                            "source": filename,
                            "filepath": filepath,
                            "type": "pdf",
                            "page": page_num + 1,
                        }
                    ))
            doc.close()
        except Exception as e:
            print(f"[TextLoader] Error loading PDF {filename}: {e}")

        return documents
