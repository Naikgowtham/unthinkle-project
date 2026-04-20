from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import google.generativeai as genai
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from backend.chunking import process_document_with_context
from backend.query_router import QueryRouter
from backend.vector_store import MultiBookVectorStore
from utils.file_helpers import (
	calculate_file_hash,
	check_duplicate_book,
	format_book_metadata,
	validate_document,
)
from utils.pdf_metadata_extractor import extract_pdf_metadata
from utils.logging_helper import get_app_logger, log_query


logger = get_app_logger()


@st.cache_data(show_spinner=False)
def _compute_kb_stats(_vector_store: MultiBookVectorStore, book_ids: tuple[str, ...]) -> dict[str, float]:
	"""Compute cached knowledge-base statistics for sidebar settings."""
	total_books = len(book_ids)
	total_chunks = 0
	total_storage_mb = 0.0

	for book_id in book_ids:
		stats = _vector_store.get_book_stats(book_id)
		total_chunks += int(stats.get("total_chunks", 0))
		total_storage_mb += float(stats.get("storage_size_mb", 0.0))

	return {
		"total_books": float(total_books),
		"total_chunks": float(total_chunks),
		"storage_mb": round(total_storage_mb, 3),
	}


@st.dialog("Confirm destructive action")
def _clear_all_books_dialog() -> None:
	"""Confirmation modal for clearing all books."""
	st.warning("This action will permanently delete all books and cannot be undone.")
	col_a, col_b = st.columns(2)
	if col_a.button("Cancel"):
		st.rerun()
	if col_b.button("Confirm Clear", type="primary"):
		success = st.session_state.vector_store.clear_all_books()
		if success:
			st.session_state.books = {}
			st.session_state.selected_book_id = None
			st.session_state.generated_answer = ""
			st.session_state.answer_error = ""
			st.toast("All books cleared", icon="✅")
			st.rerun()
		st.error("Could not clear books. Please try again.")


@st.cache_resource
def _get_vector_store() -> MultiBookVectorStore:
	"""Create and cache vector store resource for app lifetime."""
	return MultiBookVectorStore(persist_dir=str(PROJECT_ROOT / "vector_db"))


def generate_answer(query: str, search_results: list[dict[str, Any]]) -> str:
	"""Generate a synthesized answer from retrieved passages using Gemini.

	Retries up to 3 times with exponential backoff and enforces a 30-second timeout
	for each model invocation.
	"""
	api_key = os.getenv("GOOGLE_API_KEY", "")
	if not api_key:
		raise RuntimeError("GOOGLE_API_KEY is missing. Add it to .env to generate answers.")

	genai.configure(api_key=api_key)
	model_candidates = [
		"gemini-2.5-flash",
		"gemini-1.5-flash-latest",
		"gemini-pro",
	]

	context_blocks: list[str] = []
	for item in search_results[:4]:
		metadata = item.get("metadata") or {}
		book_title = metadata.get("source") or item.get("book_id") or "Unknown Book"
		page = metadata.get("page", "?")
		content = str(item.get("content") or item.get("document") or "")
		context_blocks.append(
			f"[Source: {book_title}, Page {page}]\n{content}"
		)

	formatted_context = "Context from your knowledge base:\n\n" + "\n\n".join(context_blocks)

	prompt = (
		"You are a knowledgeable assistant. Answer the user's question using ONLY the provided context from their uploaded books.\n\n"
		f"{formatted_context}\n\n"
		f"User Question: {query}\n\n"
		"Instructions:\n"
		"- Provide a clear, comprehensive answer\n"
		"- Cite sources using format: (Book Title, Page X)\n"
		"- If sources have conflicting info, mention both perspectives\n"
		"- If context is insufficient, state what's missing\n"
		"- Do NOT use external knowledge\n\n"
		"Answer:"
	)

	last_error: Exception | None = None
	for model_name in model_candidates:
		model = genai.GenerativeModel(model_name)
		for attempt in range(1, 4):
			try:
				with ThreadPoolExecutor(max_workers=1) as executor:
					future = executor.submit(model.generate_content, prompt)
					response = future.result(timeout=30)

				answer = getattr(response, "text", "")
				if not answer:
					raise RuntimeError("Gemini returned an empty answer.")
				return answer
			except FuturesTimeoutError:
				last_error = TimeoutError("Answer generation timed out after 30 seconds.")
			except Exception as exc:
				last_error = exc
				error_text = str(exc).lower()
				if "not found" in error_text or "not supported" in error_text:
					# Try next model candidate immediately.
					break

			if attempt < 3:
				time.sleep(2 ** (attempt - 1))

	raise RuntimeError(f"Failed to generate answer after retries: {last_error}")


def _make_answer_cache_key(query: str, search_results: list[dict[str, Any]]) -> str:
	"""Build a stable cache key from query and top result context."""
	payload = {
		"query": query,
		"results": [
			{
				"book_id": item.get("book_id"),
				"metadata": item.get("metadata"),
				"content": str(item.get("content") or item.get("document") or ""),
			}
			for item in search_results[:5]
		],
	}
	raw = json.dumps(payload, sort_keys=True, default=str)
	return hashlib.md5(raw.encode("utf-8")).hexdigest()


def _render_clipboard_copy_button(text: str) -> None:
	"""Render a client-side Copy button that writes text directly to clipboard."""
	payload = json.dumps(text)
	components.html(
		f"""
		<div style=\"display:flex;justify-content:flex-end;\">
			<button
				onclick='(async function() {{
					const value = {payload};
					const btn = document.getElementById("copy-answer-btn");
					try {{
						if (navigator.clipboard && window.isSecureContext) {{
							await navigator.clipboard.writeText(value);
						}} else {{
							const ta = document.createElement("textarea");
							ta.value = value;
							document.body.appendChild(ta);
							ta.focus();
							ta.select();
							document.execCommand("copy");
							document.body.removeChild(ta);
						}}
						btn.innerText = "Copied";
						setTimeout(() => btn.innerText = "Copy", 1200);
					}} catch (e) {{
						btn.innerText = "Failed";
						setTimeout(() => btn.innerText = "Copy", 1200);
					}}
				}})();'
				id=\"copy-answer-btn\"
				style=\"
					background:#0f172a;
					color:#e5e7eb;
					border:1px solid #334155;
					border-radius:10px;
					padding:8px 14px;
					font-weight:600;
					cursor:pointer;
				\"
			>
				Copy
			</button>
		</div>
		""",
		height=45,
	)


def _initialize_session_state() -> None:
	"""Initialize shared Streamlit session state objects."""
	load_dotenv(PROJECT_ROOT / ".env")

	if "vector_store" not in st.session_state:
		st.session_state.vector_store = _get_vector_store()

	if "books" not in st.session_state:
		st.session_state.books = st.session_state.vector_store.list_books()

	if "query_router" not in st.session_state:
		gemini_api_key = os.getenv("GOOGLE_API_KEY", "")
		if gemini_api_key:
			st.session_state.query_router = QueryRouter(
				vector_store=st.session_state.vector_store,
				gemini_api_key=gemini_api_key,
			)
		else:
			st.session_state.query_router = None

	if "selected_book_id" not in st.session_state:
		st.session_state.selected_book_id = None

	if "upload_in_progress" not in st.session_state:
		st.session_state.upload_in_progress = False

	if "chunk_size" not in st.session_state:
		st.session_state.chunk_size = 1000
	if "chunk_overlap" not in st.session_state:
		st.session_state.chunk_overlap = 200
	if "search_k" not in st.session_state:
		st.session_state.search_k = 4

	if "last_query" not in st.session_state:
		st.session_state.last_query = ""
	if "last_answer" not in st.session_state:
		st.session_state.last_answer = ""
	if "last_sources" not in st.session_state:
		st.session_state.last_sources = []
	if "last_answer_seconds" not in st.session_state:
		st.session_state.last_answer_seconds = None
	if "last_answer_timestamp" not in st.session_state:
		st.session_state.last_answer_timestamp = ""
	if "answer_error" not in st.session_state:
		st.session_state.answer_error = ""
	if "retry_payload" not in st.session_state:
		st.session_state.retry_payload = None


def _sidebar_upload_section() -> None:
	"""Render upload inputs and process uploaded documents."""
	st.sidebar.subheader("Upload Books")

	uploaded_files = st.sidebar.file_uploader(
		"Upload document files",
		type=["pdf", "txt"],
		accept_multiple_files=True,
		help="200MB per file • PDF or TXT",
	)

	add_clicked = st.sidebar.button(
		"Add to Knowledge Base",
		disabled=st.session_state.upload_in_progress,
	)

	if not add_clicked:
		return

	if not uploaded_files:
		st.sidebar.error("Please upload at least one PDF or TXT file.")
		return

	data_dir = PROJECT_ROOT / "data"
	data_dir.mkdir(parents=True, exist_ok=True)
	added_count = 0
	st.session_state.upload_in_progress = True

	with st.spinner("Adding books to knowledge base..."):
		for uploaded_file in uploaded_files:
			file_path = data_dir / uploaded_file.name
			file_path.write_bytes(uploaded_file.getbuffer())

			try:
				file_suffix = file_path.suffix.lower()
				if file_suffix == ".pdf":
					pdf_meta = extract_pdf_metadata(str(file_path))
					title = str(pdf_meta.get("title") or Path(uploaded_file.name).stem.strip() or "Untitled")
					author = str(pdf_meta.get("author") or "Unknown")
				else:
					title = str(Path(uploaded_file.name).stem.strip() or "Untitled")
					author = "Unknown"

				is_valid, _ = validate_document(str(file_path))
				if not is_valid:
					st.toast("Could not add one of the files.", icon="⚠️")
					logger.error("Validation failed for %s", uploaded_file.name)
					continue

				file_hash = calculate_file_hash(str(file_path))
				is_duplicate, _ = check_duplicate_book(
					file_hash=file_hash,
					existing_books=st.session_state.books,
				)
				if is_duplicate:
					continue

				metadata = format_book_metadata(
					title=title,
					author=author,
					file_hash=file_hash,
				)
				book_id = str(metadata["id"])
				book_metadata = {
					"book_id": book_id,
					"title": metadata["title"],
					"author": metadata["author"],
					"upload_date": metadata["upload_date"],
					"file_hash": metadata["file_hash"],
				}

				chunk_success, chunks, _ = process_document_with_context(str(file_path), book_metadata)
				if not chunk_success:
					st.toast("Could not add one of the files.", icon="⚠️")
					logger.error("Chunking failed for %s", uploaded_file.name)
					continue

				status = st.session_state.vector_store.ingest_book(
					file_path=str(file_path),
					book_metadata=book_metadata,
					chunks=chunks,
				)
				if not status.get("success"):
					st.toast("Could not add one of the files.", icon="⚠️")
					logger.error(
						"Ingestion failed for %s: %s",
						uploaded_file.name,
						status.get("error", "unknown"),
					)
					continue

				st.session_state.books[book_id] = book_metadata
				added_count += 1
			except Exception:
				logger.exception("Unexpected error while adding %s", uploaded_file.name)
				st.toast("Could not add one of the files.", icon="⚠️")

	st.session_state.upload_in_progress = False
	st.sidebar.success(f"✅ Added {added_count} book(s) to knowledge base")


def _sidebar_active_books() -> None:
	"""Render active books with delete controls."""
	books = st.session_state.books
	st.sidebar.markdown(f"### 📚 Active Books ({len(books)})")

	if not books:
		st.sidebar.info("No active books yet.")
		return

	for book_id, metadata in list(books.items()):
		title = metadata.get("title", "Unknown Title")
		author = metadata.get("author", "Unknown")

		with st.sidebar.container(border=True):
			row = st.columns([0.86, 0.14])
			row[0].markdown(f"**{title}**")
			row[0].caption(author)
			if row[1].button("🗑️", key=f"delete_{book_id}"):
				deleted = st.session_state.vector_store.delete_book(book_id)
				if deleted:
					del st.session_state.books[book_id]
					if st.session_state.selected_book_id == book_id:
						st.session_state.selected_book_id = None
					logger.info("Book removed from UI: %s", title)
					st.rerun()
				logger.error("Book deletion failed in UI: %s", title)

	selected_book_id = st.session_state.get("selected_book_id")
	if selected_book_id and selected_book_id in books:
		stats = st.session_state.vector_store.get_book_stats(selected_book_id)
		selected_meta = books[selected_book_id]
		st.sidebar.markdown("#### 📊 Book Statistics")
		st.sidebar.write(f"Chunks: {stats.get('total_chunks', 0)}")
		st.sidebar.write(f"Upload date: {selected_meta.get('upload_date', 'N/A')}")
		file_hash = str(selected_meta.get("file_hash") or "")
		if file_hash:
			st.sidebar.write(f"File hash: {file_hash[:8]}")


def _sidebar_settings() -> None:
	"""Render sidebar settings panel."""
	books = st.session_state.books
	stats = _compute_kb_stats(
		st.session_state.vector_store,
		tuple(sorted(books.keys())),
	)

	with st.sidebar.expander("⚙️ Settings", expanded=False):
		st.markdown(
			"""
			<style>
			section[data-testid="stSidebar"] .danger-zone {
				border: 1px solid #7f1d1d;
				background: rgba(127, 29, 29, 0.18);
				border-radius: 10px;
				padding: 10px;
				margin-top: 8px;
			}
			section[data-testid="stSidebar"] button[kind="primary"] {
				background-color: #b91c1c !important;
				border-color: #b91c1c !important;
			}
			</style>
			""",
			unsafe_allow_html=True,
		)

		st.write(f"Total books: {int(stats['total_books'])}")
		st.write(f"Total chunks: {int(stats['total_chunks'])}")
		st.write(f"Storage used: {stats['storage_mb']:.2f} MB")

		export_json = st.session_state.vector_store.export_book_metadata()
		st.download_button(
			"Export Metadata",
			data=export_json,
			file_name=f"knowledge_base_metadata_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json",
			mime="application/json",
		)

		st.markdown('<div class="danger-zone">', unsafe_allow_html=True)
		st.markdown("**⚠️ Danger Zone**")
		confirm_clear = st.checkbox("I understand this will delete ALL books permanently")
		if st.button("Clear All Books", type="primary", disabled=not confirm_clear):
			_clear_all_books_dialog()
		st.markdown("</div>", unsafe_allow_html=True)

		show_advanced = st.checkbox("Show advanced options")
		if show_advanced:
			st.session_state.chunk_size = st.slider(
				"Chunk size",
				min_value=300,
				max_value=4000,
				value=int(st.session_state.chunk_size),
				step=100,
			)
			st.session_state.chunk_overlap = st.slider(
				"Chunk overlap",
				min_value=0,
				max_value=1000,
				value=int(st.session_state.chunk_overlap),
				step=50,
			)
			st.session_state.search_k = st.number_input(
				"Search k",
				min_value=1,
				max_value=20,
				value=int(st.session_state.search_k),
				step=1,
			)
			if st.button("Apply"):
				st.toast("Advanced settings applied", icon="✅")

		if st.button("Test API Connection"):
			with st.spinner("Testing connection..."):
				api_key = os.getenv("GOOGLE_API_KEY", "")
				if not api_key:
					st.error("❌ Connection failed: GOOGLE_API_KEY is missing")
				else:
					try:
						genai.configure(api_key=api_key)
						test_model = genai.GenerativeModel("gemini-1.5-flash")
						with ThreadPoolExecutor(max_workers=1) as executor:
							future = executor.submit(test_model.generate_content, "Reply with: OK")
							_ = future.result(timeout=30)
						st.success("✅ Connected to Gemini API")
					except Exception as exc:
						st.error(f"❌ Connection failed: {exc}")


def _distance_to_score(distance: Any) -> float:
	"""Convert vector distance to relevance score in [0, 1]."""
	try:
		if distance is None:
			return 0.0
		value = float(distance)
		if value < 0:
			value = 0.0
		return 1.0 / (1.0 + value)
	except (TypeError, ValueError):
		return 0.0


def _normalize_result_item(item: dict[str, Any]) -> dict[str, Any]:
	"""Normalize heterogeneous search result shapes into one schema."""
	metadata = item.get("metadata") or {}
	content = item.get("content") or item.get("document") or ""
	book_id = item.get("book_id") or metadata.get("book_id", "")

	if "score" in item and item.get("score") is not None:
		score = float(item.get("score", 0.0))
	elif item.get("distance") is not None:
		score = _distance_to_score(item.get("distance"))
	else:
		score = None

	return {
		"content": content,
		"metadata": metadata,
		"score": score,
		"book_id": book_id,
	}


def _render_search_results(results: list[dict[str, Any]]) -> None:
	"""Render ranked search results in styled expandable cards."""
	st.markdown(
		"""
		<style>
		.result-card {
			background: #161a22;
			border: 1px solid #2b313d;
			border-radius: 10px;
			padding: 0.35rem 0.5rem;
			margin-bottom: 0.5rem;
			box-shadow: 0 2px 6px rgba(0,0,0,0.18);
			transition: border-color 0.2s ease, box-shadow 0.2s ease;
		}
		.result-card:hover {
			border-color: #4d5870;
			box-shadow: 0 4px 14px rgba(0,0,0,0.35);
		}
		.result-badge {
			display: inline-block;
			font-size: 0.75rem;
			padding: 0.15rem 0.45rem;
			border-radius: 999px;
			margin-right: 0.35rem;
			color: #d7deea;
			background: #2a3140;
			border: 1px solid #3b4559;
		}
		</style>
		""",
		unsafe_allow_html=True,
	)

	if not results:
		st.warning("No relevant passages found. Try rephrasing your question.")
		return

	def _parse_page_num(value: Any) -> int:
		try:
			return int(value)
		except (TypeError, ValueError):
			return 10**9

	has_scores = any(row.get("score") is not None for row in results)
	if has_scores:
		results = sorted(
			results,
			key=lambda row: float(row.get("score") or 0.0),
			reverse=True,
		)
	else:
		results = sorted(
			results,
			key=lambda row: (
				str(row.get("book_id") or ""),
				_parse_page_num((row.get("metadata") or {}).get("page")),
			),
		)

	st.markdown(f"### Found {len(results)} relevant passages")

	if "show_all_results" not in st.session_state:
		st.session_state.show_all_results = False

	show_all = st.session_state.show_all_results
	visible_results = results if show_all or len(results) <= 5 else results[:5]

	if len(results) > 5:
		btn_label = "Show Less" if show_all else "Show More Results"
		if st.button(btn_label, key="toggle_results_visibility"):
			st.session_state.show_all_results = not st.session_state.show_all_results
			st.rerun()

	for idx, result in enumerate(visible_results):
		metadata = result.get("metadata") or {}
		source = metadata.get("source") or result.get("book_id") or "Unknown Source"
		page = metadata.get("page", "?")
		score = result.get("score")
		content = str(result.get("content") or "")
		preview = content[:300] + ("..." if len(content) > 300 else "")
		book_id = str(result.get("book_id") or metadata.get("book_id") or "N/A")
		chapter_name = metadata.get("chapter") or metadata.get("chapter_name")

		score_badge = ""
		if score is not None:
			score_pct = max(0, min(100, int(round(float(score) * 100))))
			score_badge = f" • {score_pct}%"

		header = f"📄 {source} (Page {page}){score_badge}"
		st.markdown('<div class="result-card">', unsafe_allow_html=True)
		with st.expander(header, expanded=False):
			badge_col, _ = st.columns([0.85, 0.15])
			badge_col.markdown(
				(
					f'<span class="result-badge">Book ID: {book_id}</span>'
					f'<span class="result-badge">Page: {page}</span>'
				),
				unsafe_allow_html=True,
			)
			if chapter_name:
				st.caption(f"Chapter: {chapter_name}")

			st.write(preview)
			if len(content) > 300:
				with st.expander("Show full content", expanded=False):
					st.write(content)
		st.markdown("</div>", unsafe_allow_html=True)


def _main_query_interface() -> None:
	"""Render direct query->answer flow (no separate intermediate result section)."""
	st.markdown(
		"""
		<style>
		.header-note { color: #c8cfde; margin-bottom: 0.75rem; }
		.answer-box {
			background: #171b24;
			border: 1px solid #334055;
			border-radius: 10px;
			padding: 12px;
			margin-top: 10px;
		}
		</style>
		""",
		unsafe_allow_html=True,
	)

	st.markdown('<div class="header-note">Use the sidebar to upload, manage, and remove books.</div>', unsafe_allow_html=True)
	st.markdown("#### Ask your query")

	query = st.text_input(
		"Query",
		placeholder="Ask a question about your books...",
		label_visibility="collapsed",
	)

	search_clicked = st.button(
		"Search",
		type="primary",
		disabled=(not query.strip()) or (not bool(st.session_state.books)),
	)

	status_slot = st.empty()
	strategy_slot = st.empty()
	answer_slot = st.empty()

	def _render_answer_block() -> None:
		if not st.session_state.last_answer:
			return
		with answer_slot.container():
			with st.container(border=True):
				top_left, top_right = st.columns([0.8, 0.2])
				top_left.markdown("#### ✅ Answer")
				with top_right:
					_render_clipboard_copy_button(st.session_state.last_answer)

				st.info(st.session_state.last_answer)

			if st.session_state.last_answer_seconds is not None:
				st.caption(f"Generated in {st.session_state.last_answer_seconds:.2f}s")
			if st.session_state.last_answer_timestamp:
				st.caption(f"Generated at {st.session_state.last_answer_timestamp}")

	if not search_clicked:
		_render_answer_block()
		return

	# New search: clear previous displayed answer state first.
	st.session_state.last_answer = ""
	st.session_state.last_sources = []
	st.session_state.last_answer_seconds = None
	st.session_state.last_answer_timestamp = ""
	st.session_state.answer_error = ""
	st.session_state.retry_payload = None

	if not st.session_state.books:
		status_slot.warning("⚠️ Please upload books first")
		return

	if len(query.strip().split()) < 2:
		status_slot.warning("Your query seems too vague. Please be more specific.")
		return

	results: list[dict[str, Any]] = []
	with st.spinner("Searching knowledge base..."):
		available_books = []
		for book_id, metadata in st.session_state.books.items():
			item = dict(metadata)
			item["book_id"] = book_id
			available_books.append(item)
		try:
			if st.session_state.get("query_router") is None:
				raise RuntimeError("Router unavailable")
			routing = st.session_state.query_router.route_query(query, available_books)
			strategy_slot.info(f"🎯 Search Strategy: {routing.get('reasoning', '')}")
			results = st.session_state.query_router.execute_search(query, routing, k=4)
		except Exception:
			logger.exception("Auto-detect failed; falling back to all books")
			results = [_normalize_result_item(item) for item in st.session_state.vector_store.search_all_books(query, k=4)]

	if not results:
		status_slot.error("No relevant information found in your books")
		return

	results = sorted(results, key=lambda row: float(row.get("score") or 0.0), reverse=True)[:4]
	search_duration = 0.0
	_ = search_duration
	log_query(query=query, results_count=len(results), search_time=0.0)

	with st.spinner("Generating answer..."):
		start = time.perf_counter()
		try:
			answer = generate_answer(query=query, search_results=results)
			elapsed = time.perf_counter() - start
			st.session_state.last_query = query
			st.session_state.last_answer = answer
			st.session_state.last_sources = results
			st.session_state.last_answer_seconds = elapsed
			st.session_state.last_answer_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
		except Exception:
			st.session_state.answer_error = "Could not generate answer right now."
			st.session_state.retry_payload = {"query": query, "results": results}
			st.toast("Failed to generate answer. Please retry.", icon="❌")
			logger.exception("Answer generation failed")

	if st.session_state.answer_error:
		status_slot.error(st.session_state.answer_error)
		if st.button("Retry", key="retry_answer_btn") and st.session_state.retry_payload:
			payload = st.session_state.retry_payload
			with st.spinner("Generating answer..."):
				start = time.perf_counter()
				try:
					answer = generate_answer(
						query=str(payload["query"]),
						search_results=list(payload["results"]),
					)
					elapsed = time.perf_counter() - start
					st.session_state.last_query = str(payload["query"])
					st.session_state.last_answer = answer
					st.session_state.last_sources = list(payload["results"])
					st.session_state.last_answer_seconds = elapsed
					st.session_state.last_answer_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
					st.session_state.answer_error = ""
					st.session_state.retry_payload = None
				except Exception:
					st.toast("Retry failed. Please try again.", icon="❌")
					logger.exception("Answer generation retry failed")

	_render_answer_block()


def main() -> None:
	"""Run the Streamlit app."""
	st.set_page_config(
		page_title="Multi-Book Knowledge Base",
		page_icon="📚",
		layout="wide",
	)

	_initialize_session_state()

	st.title("📚 Multi-Book Knowledge Base")

	_sidebar_upload_section()
	_sidebar_active_books()
	_main_query_interface()

	if st.session_state.get("query_router") is None:
		st.warning("GOOGLE_API_KEY not found. Query routing is unavailable until configured.")


if __name__ == "__main__":
	main()
