from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Tuple

try:
	from langchain_core.documents import Document
except Exception:  # pragma: no cover - fallback for older langchain versions
	from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def process_pdf_with_context(
	file_path: str,
	book_metadata: dict,
) -> Tuple[bool, List[Document], str]:
	"""Load a PDF, prepend per-page context headers, and return split chunks.

	Args:
		file_path: Path to the source PDF file.
		book_metadata: Dictionary containing at least ``title``, ``author``, and
			``book_id`` (fallbacks are applied when missing).

	Returns:
		Tuple of ``(success, chunks, error_msg)``.
	"""
	pdf_path = Path(file_path)
	if not pdf_path.exists():
		return False, [], "File not found. Please upload the PDF again."

	title = str(book_metadata.get("title") or pdf_path.stem)
	author = str(book_metadata.get("author") or "Unknown")
	book_id = str(book_metadata.get("book_id") or pdf_path.stem)

	splitter = RecursiveCharacterTextSplitter(
		chunk_size=1000,
		chunk_overlap=200,
	)

	try:
		pages = PyPDFLoader(str(pdf_path)).load()
	except Exception as exc:
		error_text = str(exc).lower()
		if "encrypted" in error_text or "password" in error_text:
			return False, [], "This PDF is password-protected. Please upload an unlocked file."
		if "corrupt" in error_text or "malformed" in error_text or "pdfreaderror" in error_text:
			return False, [], "This PDF appears to be corrupted and could not be read."
		return False, [], "Could not read this PDF. Please try a different file."

	if not pages:
		return False, [], "This PDF has no readable pages. Please upload a non-empty document."

	chunks: List[Document] = []

	try:
		for page_index, page_doc in enumerate(pages, start=1):
			raw_page_number = page_doc.metadata.get("page", page_index - 1)
			page_number = int(raw_page_number) + 1

			page_text = page_doc.page_content or ""
			contextual_content = (
				f"[BOOK: {title}]\n"
				f"[AUTHOR: {author}]\n"
				f"[PAGE: {page_number}]\n\n"
				f"{page_text}"
			)

			split_texts = splitter.split_text(contextual_content)
			for split_text in split_texts:
				if not split_text.strip():
					continue
				chunks.append(
					Document(
						page_content=split_text,
						metadata={
							"source": title,
							"page": page_number,
							"book_id": book_id,
						},
					)
				)
	except Exception as exc:
		return False, [], "We couldn't process this PDF content. Please try another file."

	if not chunks:
		return False, [], "No text could be extracted from this PDF."

	return True, chunks, ""


def calculate_pdf_hash(file_path: str) -> str:
	"""Calculate and return the MD5 hash for a PDF file.

	Args:
		file_path: Path to the PDF file.

	Returns:
		MD5 digest as a lowercase hexadecimal string.
	"""
	md5 = hashlib.md5()
	with open(file_path, "rb") as f:
		for block in iter(lambda: f.read(8192), b""):
			md5.update(block)
	return md5.hexdigest()
