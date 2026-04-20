from __future__ import annotations

from datetime import datetime
import json
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import RLock
from typing import Any

import chromadb
try:
	from langchain_core.documents import Document
except Exception:  # pragma: no cover - fallback for older langchain versions
	from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.logging_helper import get_app_logger


logger = get_app_logger()


class MultiBookVectorStore:
	"""ChromaDB wrapper that isolates each book in its own collection.

	Collection naming convention: ``book_{book_id}``.
	"""

	_active_collections: "OrderedDict[str, Any]" = OrderedDict()
	_MAX_CACHE_SIZE = 5

	def __init__(self, persist_dir: str = "vector_db") -> None:
		"""Initialize a persistent ChromaDB client.

		Args:
			persist_dir: Directory path for persistent ChromaDB data.
		"""
		base_dir = Path(__file__).resolve().parents[1]
		persist_path = Path(persist_dir)
		if not persist_path.is_absolute():
			persist_path = base_dir / persist_path

		persist_path.mkdir(parents=True, exist_ok=True)

		self.persist_dir = persist_path
		self._client_lock = RLock()
		self._cache_lock = RLock()
		self.client = chromadb.PersistentClient(path=str(self.persist_dir))
		self.splitter = RecursiveCharacterTextSplitter(
			chunk_size=2000,
			chunk_overlap=200,
		)
		self.available_books = self._scan_available_books()

	@staticmethod
	def _collection_name(book_id: str) -> str:
		"""Return the internal collection name for a given book id."""
		return f"book_{book_id}"

	def _scan_available_books(self) -> dict[str, dict[str, Any]]:
		"""Scan ChromaDB for available book collections without loading documents."""
		books: dict[str, dict[str, Any]] = {}
		try:
			with self._client_lock:
				items = self.client.list_collections()
			for item in items:
				name = item.name if hasattr(item, "name") else str(item)
				if not name.startswith("book_"):
					continue

				book_id = name.removeprefix("book_")
				metadata = item.metadata if hasattr(item, "metadata") else None
				if metadata is None:
					with self._client_lock:
						collection = self.client.get_collection(name=name)
					metadata = collection.metadata
				books[book_id] = dict(metadata or {})
		except Exception:
			logger.exception("Failed to scan available Chroma collections")
			return {}

		return books

	def ingest_book(
		self,
		file_path: str,
		book_metadata: dict[str, Any],
		chunks: list[Document] | None = None,
		overwrite: bool = False,
	) -> dict[str, Any]:
		"""Ingest a document into its own namespaced collection.

		The method creates/replaces a collection named ``book_{book_id}``, stores
		collection metadata (title, author, upload_date), splits the PDF into
		chunks, and inserts chunk documents with per-chunk metadata.

		Args:
			file_path: Path to the source document.
			book_metadata: Metadata that should include ``book_id`` and can include
				``title``, ``author``, and ``upload_date``.

		Returns:
			Status dictionary: ``{"success": bool, "chunks_added": int, "error": str}``.
		"""
		source_path = Path(file_path)
		if not source_path.exists():
			return {
				"success": False,
				"chunks_added": 0,
				"error": "Invalid file path.",
			}

		raw_book_id = str(book_metadata.get("book_id") or source_path.stem)
		book_id = raw_book_id.strip().replace(" ", "_")
		if not book_id:
			return {
				"success": False,
				"chunks_added": 0,
				"error": "Missing book identifier.",
			}

		collection_name = self._collection_name(book_id)
		existing_collection = self.get_collection(book_id)
		if existing_collection is not None and not overwrite:
			return {
				"success": False,
				"chunks_added": 0,
				"error": "This book already exists. Choose overwrite to replace it.",
			}

		collection_metadata = {
			"book_id": book_id,
			"title": str(book_metadata.get("title") or source_path.stem),
			"author": str(book_metadata.get("author") or "Unknown"),
			"file_hash": str(book_metadata.get("file_hash") or ""),
			"upload_date": str(
				book_metadata.get("upload_date")
				or datetime.utcnow().date().isoformat()
			),
		}

		try:
			# Replace existing collection for deterministic re-ingestion.
			if existing_collection is not None:
				with self._client_lock:
					self.client.delete_collection(name=collection_name)
				with self._cache_lock:
					self._active_collections.pop(book_id, None)

			if chunks is None:
				if source_path.suffix.lower() != ".pdf":
					return {
						"success": False,
						"chunks_added": 0,
						"error": "Automatic parsing currently supports PDF only.",
					}
				pages = PyPDFLoader(str(source_path)).load()
				chunks = self.splitter.split_documents(pages)

			if not chunks:
				return {
					"success": False,
					"chunks_added": 0,
					"error": "No readable content was found in this document.",
				}

			collection = None
			last_error: Exception | None = None
			for attempt in range(1, 4):
				try:
					with self._client_lock:
						collection = self.client.create_collection(
							name=collection_name,
							metadata=collection_metadata,
						)
					break
				except Exception as exc:
					last_error = exc
					if attempt < 3:
						time.sleep(2 ** (attempt - 1))

			if collection is None:
				logger.exception("Collection creation failed for %s", book_id)
				return {
					"success": False,
					"chunks_added": 0,
					"error": "Could not access knowledge base. Please restart the app.",
				}

			documents: list[str] = []
			metadatas: list[dict[str, Any]] = []
			ids: list[str] = []

			for idx, chunk in enumerate(chunks):
				documents.append(chunk.page_content)
				metadatas.append(
					{
						"source": str(source_path),
						"page": int(chunk.metadata.get("page", -1)),
						"chunk_id": idx,
						"book_id": book_id,
					}
				)
				ids.append(f"{book_id}_{idx}")

			last_add_error: Exception | None = None
			for attempt in range(1, 4):
				try:
					collection.add(documents=documents, metadatas=metadatas, ids=ids)
					with self._cache_lock:
						self._active_collections[book_id] = collection
						self._active_collections.move_to_end(book_id)
						while len(self._active_collections) > self._MAX_CACHE_SIZE:
							evicted_book_id, _ = self._active_collections.popitem(last=False)
							logger.info("LRU cache evicted collection: %s", evicted_book_id)
					self.available_books[book_id] = dict(collection_metadata)
					logger.info("Book ingested: %s (%d chunks)", book_id, len(ids))
					return {
						"success": True,
						"chunks_added": len(ids),
						"error": "",
					}
				except Exception as exc:
					last_add_error = exc
					if attempt < 3:
						time.sleep(2 ** (attempt - 1))

			logger.exception("Collection write failed for %s", book_id)
			_ = last_add_error
			return {
				"success": False,
				"chunks_added": 0,
				"error": "Could not access knowledge base. Please restart the app.",
			}
		except Exception:
			logger.exception("Ingestion failed for %s", book_id)
			return {
				"success": False,
				"chunks_added": 0,
				"error": "Something went wrong while adding the book. Please try again.",
			}

	def get_collection(self, book_id: str):
		"""Retrieve a specific book collection.

		Returns None if the collection does not exist.
		"""
		if not book_id:
			return None

		with self._cache_lock:
			if book_id in self._active_collections:
				self._active_collections.move_to_end(book_id)
				return self._active_collections[book_id]

		collection_name = self._collection_name(book_id)
		try:
			with self._client_lock:
				collection = self.client.get_collection(name=collection_name)
		except Exception:
			return None

		with self._cache_lock:
			self._active_collections[book_id] = collection
			self._active_collections.move_to_end(book_id)
			while len(self._active_collections) > self._MAX_CACHE_SIZE:
				evicted_book_id, _ = self._active_collections.popitem(last=False)
				logger.info("LRU cache evicted collection: %s", evicted_book_id)

		return collection

	def is_collection_cached(self, book_id: str) -> bool:
		"""Return True when a collection is currently present in in-memory cache."""
		with self._cache_lock:
			return book_id in self._active_collections

	def clear_collection_cache(self) -> None:
		"""Clear in-memory collection cache without deleting persisted data."""
		with self._cache_lock:
			self._active_collections.clear()
		logger.info("Collection cache cleared")

	def refresh_available_books(self) -> dict[str, dict[str, Any]]:
		"""Rescan ChromaDB and refresh available books index."""
		self.available_books = self._scan_available_books()
		return dict(self.available_books)

	def list_books(self) -> dict[str, dict[str, Any]]:
		"""List all books indexed in ChromaDB.

		Returns:
			Mapping of ``book_id`` to collection metadata.
		"""
		if not self.available_books:
			self.available_books = self._scan_available_books()
		return dict(self.available_books)

	def delete_book(self, book_id: str) -> bool:
		"""Delete a specific book collection.

		Returns:
			True if deleted, False if missing or deletion failed.
		"""
		collection = self.get_collection(book_id)
		if collection is None:
			return False

		try:
			with self._client_lock:
				self.client.delete_collection(name=self._collection_name(book_id))
			with self._cache_lock:
				self._active_collections.pop(book_id, None)
			self.available_books.pop(book_id, None)
			logger.info("Book deleted: %s", book_id)
			return True
		except Exception:
			return False

	def search_book(self, book_id: str, query: str, k: int = 4) -> list[dict[str, Any]]:
		"""Search within a single book collection.

		Args:
			book_id: Target book identifier.
			query: Natural language search query.
			k: Number of results.

		Returns:
			List of result dicts with document text, metadata, and distance.
		"""
		collection = self.get_collection(book_id)
		if collection is None:
			return []

		try:
			result = collection.query(
				query_texts=[query],
				n_results=max(1, k),
				include=["documents", "metadatas", "distances"],
			)
			return self._normalize_query_result(result, fallback_book_id=book_id)
		except Exception:
			return []

	def search_all_books(self, query: str, k: int = 4) -> list[dict[str, Any]]:
		"""Search across all book collections and merge ranked results.

		Args:
			query: Natural language search query.
			k: Maximum number of merged results to return.

		Returns:
			Merged list of result dicts tagged with ``book_id``.
		"""
		merged: list[dict[str, Any]] = []
		book_ids = list(self.list_books().keys())
		if not book_ids:
			return []

		with ThreadPoolExecutor(max_workers=3) as executor:
			futures = {
				executor.submit(self.search_book, book_id, query, k): book_id
				for book_id in book_ids
			}
			for future in as_completed(futures):
				try:
					merged.extend(future.result())
				except Exception:
					logger.exception("Parallel search failed for %s", futures[future])

		merged.sort(key=lambda item: item.get("distance", float("inf")))
		return merged[: max(1, k)]

	def get_book_stats(self, book_id: str) -> dict[str, Any]:
		"""Get statistics and metadata for a single book collection.

		Returns an empty dictionary when collection does not exist.
		"""
		collection = self.get_collection(book_id)
		if collection is None:
			return {}

		try:
			total_chunks = int(collection.count())
			# Heuristic estimate: average ~2KB text + overhead per chunk.
			storage_size_mb = round((total_chunks * 2.5) / 1024, 3)
			return {
				"total_chunks": total_chunks,
				"collection_name": collection.name,
				"metadata": dict(collection.metadata or {}),
				"storage_size_mb": storage_size_mb,
			}
		except Exception:
			return {}

	def export_book_metadata(self) -> str:
		"""Export all book collection metadata and stats as JSON."""
		export_payload: dict[str, Any] = {
			"exported_at": datetime.utcnow().isoformat() + "Z",
			"books": {},
		}

		books = self.list_books()
		for book_id, metadata in books.items():
			stats = self.get_book_stats(book_id)
			export_payload["books"][book_id] = {
				"metadata": metadata,
				"stats": stats,
			}

		return json.dumps(export_payload, indent=2, ensure_ascii=False)

	def clear_all_books(self) -> bool:
		"""Delete all collections and reinitialize persistent client state."""
		try:
			with self._client_lock:
				collections = self.client.list_collections()
				for item in collections:
					name = item.name if hasattr(item, "name") else str(item)
					self.client.delete_collection(name=name)

			# Reset client state after destructive clear.
			self.client = chromadb.PersistentClient(path=str(self.persist_dir))
			self.clear_collection_cache()
			self.available_books = {}
			return True
		except Exception:
			return False

	@staticmethod
	def _normalize_query_result(
		result: dict[str, Any],
		fallback_book_id: str,
	) -> list[dict[str, Any]]:
		"""Convert Chroma query payload into a flat result list."""
		documents = (result.get("documents") or [[]])[0]
		metadatas = (result.get("metadatas") or [[]])[0]
		distances = (result.get("distances") or [[]])[0]

		normalized: list[dict[str, Any]] = []
		for i, document in enumerate(documents):
			metadata = metadatas[i] if i < len(metadatas) and metadatas[i] else {}
			distance = distances[i] if i < len(distances) else None

			normalized.append(
				{
					"book_id": metadata.get("book_id", fallback_book_id),
					"document": document,
					"metadata": metadata,
					"distance": distance,
				}
			)

		return normalized
