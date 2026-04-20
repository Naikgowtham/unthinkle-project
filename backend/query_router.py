from __future__ import annotations

import json
import re
import time
from typing import Any, List

import google.generativeai as genai

from backend.vector_store import MultiBookVectorStore


class QueryRouter:
	"""Routes user queries to one or more books using Gemini classification."""

	def __init__(self, vector_store: MultiBookVectorStore, gemini_api_key: str):
		"""Initialize query router.

		Args:
			vector_store: Multi-book vector store instance.
			gemini_api_key: Google Gemini API key.
		"""
		self.vector_store = vector_store
		genai.configure(api_key=gemini_api_key)
		self.model = genai.GenerativeModel("gemini-pro")

	def route_query(self, query: str, available_books: List[dict]) -> dict[str, Any]:
		"""Classify query intent and determine target books.

		Args:
			query: User query text.
			available_books: List of book metadata dictionaries.

		Returns:
			Routing decision dictionary with keys: ``intent``, ``target_books``,
			and ``reasoning``.
		"""
		formatted_book_list = self._format_available_books(available_books)

		prompt = (
			"Given these available books:\n"
			f"{formatted_book_list}\n\n"
			f"User query: \"{query}\"\n\n"
			"Classify the query intent:\n"
			"A) SPECIFIC_BOOK - Query mentions specific book/author name\n"
			"B) TOPIC_SCOPED - Query about subject matter (match by book topics)\n"
			"C) CROSS_BOOK - Comparative/synthesis query needing multiple sources\n"
			"D) GENERAL - Search all books\n\n"
			"Return ONLY valid JSON (no markdown):\n"
			"{\n"
			'    "intent": "A/B/C/D",\n'
			'    "target_books": ["book_id1", "book_id2"],\n'
			'    "reasoning": "brief explanation"\n'
			"}"
		)

		raw_text = self._call_gemini_with_retries(prompt)
		decision = self._parse_routing_json(raw_text)

		valid_book_ids = {
			str(book.get("book_id"))
			for book in available_books
			if book.get("book_id") is not None
		}

		intent = str(decision.get("intent", "D")).strip().upper()
		if intent not in {"A", "B", "C", "D"}:
			intent = "D"

		target_books = decision.get("target_books", [])
		if not isinstance(target_books, list):
			target_books = []

		normalized_targets = [
			str(book_id) for book_id in target_books if str(book_id) in valid_book_ids
		]

		return {
			"intent": intent,
			"target_books": normalized_targets,
			"reasoning": str(decision.get("reasoning", "")),
		}

	def execute_search(self, query: str, routing_result: dict, k: int = 4) -> List[dict]:
		"""Execute retrieval based on routing decision.

		Args:
			query: User query text.
			routing_result: Router output containing target books.
			k: Number of top merged results to return.

		Returns:
			List of dictionaries with keys: ``content``, ``metadata``, ``score``,
			and ``book_id``.
		"""
		target_books = routing_result.get("target_books") or []
		if not isinstance(target_books, list):
			target_books = []

		if not target_books:
			target_books = list(self.vector_store.list_books().keys())

		merged_results: list[dict[str, Any]] = []
		for book_id in target_books:
			per_book_results = self.vector_store.search_book(
				book_id=str(book_id),
				query=query,
				k=max(1, k),
			)

			for item in per_book_results:
				metadata = item.get("metadata") or {}
				distance = item.get("distance")
				score = self._distance_to_score(distance)

				merged_results.append(
					{
						"content": item.get("document", ""),
						"metadata": metadata,
						"score": score,
						"book_id": item.get("book_id") or metadata.get("book_id") or str(book_id),
					}
				)

		merged_results.sort(key=lambda row: row.get("score", 0.0), reverse=True)
		return merged_results[: max(1, k)]

	def _call_gemini_with_retries(self, prompt: str) -> str:
		"""Call Gemini with exponential-backoff retries (max 3 attempts)."""
		last_error: Exception | None = None
		for attempt in range(1, 4):
			try:
				response = self.model.generate_content(prompt)
				text = getattr(response, "text", None)
				if not text:
					raise ValueError("Gemini returned empty response text.")
				return text
			except Exception as exc:
				last_error = exc
				if attempt == 3:
					break
				time.sleep(2 ** (attempt - 1))

		raise RuntimeError(f"Gemini routing call failed after 3 retries: {last_error}")

	@staticmethod
	def _format_available_books(available_books: List[dict]) -> str:
		"""Format available books list for prompt readability."""
		if not available_books:
			return "- No books available"

		lines: list[str] = []
		for book in available_books:
			title = str(book.get("title") or "Unknown Title")
			author = str(book.get("author") or "Unknown Author")
			book_id = str(book.get("book_id") or "unknown_book")
			lines.append(f"- title: {title} | author: {author} | book_id: {book_id}")
		return "\n".join(lines)

	@staticmethod
	def _strip_code_fences(text: str) -> str:
		"""Strip markdown code fences if the model includes them."""
		stripped = text.strip()
		fenced_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, flags=re.DOTALL)
		if fenced_match:
			return fenced_match.group(1).strip()
		return stripped

	def _parse_routing_json(self, raw_text: str) -> dict[str, Any]:
		"""Parse routing JSON safely and provide fallback on parse errors."""
		cleaned = self._strip_code_fences(raw_text)
		try:
			parsed = json.loads(cleaned)
			if isinstance(parsed, dict):
				return parsed
		except json.JSONDecodeError:
			pass

		# Attempt to recover by extracting first JSON object in the text.
		start = cleaned.find("{")
		end = cleaned.rfind("}")
		if start != -1 and end != -1 and end > start:
			snippet = cleaned[start : end + 1]
			try:
				parsed = json.loads(snippet)
				if isinstance(parsed, dict):
					return parsed
			except json.JSONDecodeError:
				pass

		return {
			"intent": "D",
			"target_books": [],
			"reasoning": "Unable to parse Gemini routing JSON; defaulted to general search.",
		}

	@staticmethod
	def _distance_to_score(distance: Any) -> float:
		"""Convert distance-like value to relevance score in [0, 1]."""
		try:
			if distance is None:
				return 0.0
			value = float(distance)
			if value < 0:
				value = 0.0
			return 1.0 / (1.0 + value)
		except (TypeError, ValueError):
			return 0.0
