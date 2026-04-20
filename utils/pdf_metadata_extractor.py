from __future__ import annotations

import re
from pathlib import Path

from utils.logging_helper import get_app_logger

try:
    from PyPDF2 import PdfReader
except Exception:  # pragma: no cover - fallback when PyPDF2 is unavailable
    from pypdf import PdfReader


logger = get_app_logger()


def extract_title_from_filename(filepath: str) -> str:
    """Extract a clean title from a PDF file path.

    - Removes path and extension
    - Replaces underscores/hyphens with spaces
    - Removes year markers like (2023) or [2023]
    - Removes trailing 'by Author Name' patterns
    - Title-cases the result
    """
    name = Path(filepath).stem
    cleaned = name.replace("_", " ").replace("-", " ")
    cleaned = re.sub(r"\((?:19|20)\d{2}\)", "", cleaned)
    cleaned = re.sub(r"\[(?:19|20)\d{2}\]", "", cleaned)
    cleaned = re.sub(r"\s+by\s+.+$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if not cleaned:
        cleaned = "Untitled"

    return cleaned.title()


def extract_pdf_metadata(filepath: str) -> dict[str, str | int]:
    """Extract title, author, and page count from PDF metadata.

    Falls back to filename-derived title and "Unknown" author when metadata is
    absent or extraction fails.
    """
    fallback = {
        "title": extract_title_from_filename(filepath),
        "author": "Unknown",
        "page_count": 0,
    }

    try:
        reader = PdfReader(filepath)
        metadata = reader.metadata or {}

        title = ""
        author = ""

        if isinstance(metadata, dict):
            title = str(metadata.get("/Title") or "").strip()
            author = str(metadata.get("/Author") or "").strip()
        else:
            title = str(getattr(metadata, "title", "") or "").strip()
            author = str(getattr(metadata, "author", "") or "").strip()

        return {
            "title": title or fallback["title"],
            "author": author or fallback["author"],
            "page_count": len(reader.pages),
        }
    except Exception:
        logger.warning(
            "Could not extract metadata for %s, using filename",
            Path(filepath).name,
        )
        return fallback
