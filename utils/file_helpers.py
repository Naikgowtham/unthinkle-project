from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader


def calculate_file_hash(file_path: str) -> str:
	"""Return MD5 hash for a file path as lowercase hex string."""
	md5 = hashlib.md5()
	with open(file_path, "rb") as f:
		for block in iter(lambda: f.read(8192), b""):
			md5.update(block)
	return md5.hexdigest()


def validate_document(file_path: str) -> tuple[bool, str]:
	"""Validate that a file exists, has supported type, and can be read.

	Args:
		file_path: Path to the file to validate.

	Returns:
		Tuple ``(is_valid, message)``.
	"""
	path = Path(file_path)

	if not path.exists():
		return False, "File does not exist"

	suffix = path.suffix.lower()
	if suffix not in {".pdf", ".txt"}:
		return False, "Unsupported file type. Only .pdf and .txt are allowed."

	if suffix == ".pdf":
		try:
			_ = PyPDFLoader(str(path)).load()
		except Exception as exc:
			return False, f"Invalid or corrupted PDF: {exc}"
		return True, "Valid PDF"

	try:
		text = path.read_text(encoding="utf-8")
	except UnicodeDecodeError:
		try:
			text = path.read_text(encoding="latin-1")
		except Exception as exc:
			return False, f"Invalid or unreadable TXT: {exc}"
	except Exception as exc:
		return False, f"Invalid or unreadable TXT: {exc}"

	if not text.strip():
		return False, "TXT file is empty"

	return True, "Valid TXT"


def validate_pdf(file_path: str) -> tuple[bool, str]:
	"""Backward-compatible PDF validator wrapper."""
	path = Path(file_path)
	if path.suffix.lower() != ".pdf":
		return False, "File is not a PDF (.pdf)"
	return validate_document(file_path)


def check_duplicate_book(file_hash: str, existing_books: dict) -> tuple[bool, str]:
	"""Check if a book with the same file hash already exists.

	Args:
		file_hash: MD5/SHA hash string of the uploaded file.
		existing_books: Mapping where values hold book metadata.

	Returns:
		``(True, title)`` if duplicate found, otherwise ``(False, "")``.
	"""
	for book in existing_books.values():
		metadata = book if isinstance(book, dict) else {}
		if str(metadata.get("file_hash", "")) == file_hash:
			title = str(metadata.get("title", ""))
			return True, title

	return False, ""


def generate_book_id(title: str, timestamp: str) -> str:
	"""Generate a stable, sanitized book identifier.

	Format: ``{sanitized_title}_{timestamp}``.
	"""
	sanitized = title.lower().strip()
	sanitized = re.sub(r"\s+", "_", sanitized)
	sanitized = re.sub(r"[^a-z0-9_]", "", sanitized)
	sanitized = re.sub(r"_+", "_", sanitized).strip("_")

	if not sanitized:
		sanitized = "book"

	return f"{sanitized}_{timestamp}"


def format_book_metadata(title: str, author: str, file_hash: str) -> dict[str, Any]:
	"""Create normalized metadata for an uploaded book.

	Returns a dictionary containing ``title``, ``author``, ``file_hash``, ``id``,
	and ``upload_date`` (ISO-8601 UTC timestamp).
	"""
	now = datetime.now(timezone.utc)
	upload_date = now.isoformat()
	timestamp = now.strftime("%Y%m%d%H%M%S")

	return {
		"title": title,
		"author": author,
		"file_hash": file_hash,
		"id": generate_book_id(title=title, timestamp=timestamp),
		"upload_date": upload_date,
	}
