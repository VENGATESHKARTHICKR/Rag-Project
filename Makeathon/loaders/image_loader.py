"""
DEFENCE-RAG AI — Image OCR Loader
Extracts text from images using Tesseract OCR.
"""

import os

import pytesseract
from PIL import Image, ImageEnhance, ImageFilter

import config
from loaders.text_loader import Document


class ImageLoader:
    """Load images and extract text via OCR."""

    @staticmethod
    def load_file(filepath: str) -> list[Document]:
        """Load an image file & extract text via Tesseract OCR.

        Args:
            filepath: Absolute path to the image file.

        Returns:
            List of Document objects (typically one per image).
        """
        ext = os.path.splitext(filepath)[1].lower()
        filename = os.path.basename(filepath)

        if ext not in config.IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {ext}")

        try:
            img = Image.open(filepath)

            # ── Preprocessing for better OCR accuracy ──
            img = img.convert("L")  # Grayscale
            img = ImageEnhance.Contrast(img).enhance(2.0)  # Boost contrast
            img = img.filter(ImageFilter.SHARPEN)  # Sharpen

            # ── OCR extraction ──
            text = pytesseract.image_to_string(img).strip()

            if not text:
                print(f"[ImageLoader] No text extracted from {filename}")
                return []

            return [Document(
                text=text,
                metadata={
                    "source": filename,
                    "filepath": filepath,
                    "type": "image_ocr",
                }
            )]

        except Exception as e:
            print(f"[ImageLoader] Error processing {filename}: {e}")
            return []
