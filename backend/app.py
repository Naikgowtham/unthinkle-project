import logging
import gc
import os
import re
import shutil
import stat
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parents[1]
LOG_DIR = BASE_DIR / "backend" / "logs"
LOG_FILE_PATH = LOG_DIR / "backend.log"
DATA_FOLDER_PATH = BASE_DIR / "data"
VECTOR_DB_PATH = BASE_DIR / "vector_db"
COLLECTION_NAME = "rag_docs"
EMBEDDING_BATCH_SIZE = 20
MAX_EMBED_RETRIES = 5
NETWORK_MAX_RETRIES = 4


class _ReadonlyDatabaseError(Exception):
    pass

LOG_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("unthinkle.backend")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    file_handler = logging.FileHandler(LOG_FILE_PATH)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

load_dotenv(BASE_DIR / ".env")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

VECTOR_STORE: Optional[Chroma] = None
LLM = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
IS_INDEX_READY = False


DEFAULT_CHUNK_SIZE = 2000
DEFAULT_CHUNK_OVERLAP = 200


def load_all_pdf_documents(pdf_paths: Optional[Sequence[Path]] = None):
    logger.info("Loading PDF documents from %s", DATA_FOLDER_PATH)

    if not DATA_FOLDER_PATH.exists():
        logger.info("Data folder not found. Returning empty document list.")
        return []

    if pdf_paths is None:
        pdf_files = list(DATA_FOLDER_PATH.glob("*.pdf"))
    else:
        pdf_files = [Path(path) for path in pdf_paths]

    if not pdf_files:
        logger.info("No PDF files found. Returning empty document list.")
        return []

    logger.info("Found %d PDF file(s)", len(pdf_files))

    documents = []
    for pdf_path in pdf_files:
        logger.info("Loading PDF: %s", pdf_path.name)
        loader = PyPDFLoader(str(pdf_path))
        documents.extend(loader.load())

    logger.info("Loaded %d page document chunks before splitting", len(documents))
    return documents


def get_or_create_vector_store(
    force_clean: bool = False,
    pdf_paths: Optional[Sequence[Path]] = None,
) -> Optional[Chroma]:
    global VECTOR_STORE

    logger.info("Initializing embedding model")
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

    _release_vector_store_handles()

    if force_clean and VECTOR_DB_PATH.exists():
        logger.info("Cleaning existing vector store at %s", VECTOR_DB_PATH)
        _force_remove_tree(VECTOR_DB_PATH)

    if not force_clean and has_existing_index():
        logger.info("Using existing vector store at %s", VECTOR_DB_PATH)
        return Chroma(
            persist_directory=str(VECTOR_DB_PATH),
            embedding_function=embeddings,
            collection_name=COLLECTION_NAME,
        )

    logger.info("Creating new vector store in %s", VECTOR_DB_PATH)
    documents = load_all_pdf_documents(pdf_paths=pdf_paths)
    if not documents:
        logger.info("No documents found. System starting in IDLE mode.")
        return None

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
    ).split_documents(documents)

    logger.info("Created %d split chunks", len(chunks))

    vectorstore = Chroma(
        persist_directory=str(VECTOR_DB_PATH),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )

    for rebuild_attempt in range(1, 3):
        try:
            for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
                batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
                logger.info(
                    "Embedding batch %d-%d of %d",
                    start + 1,
                    min(start + EMBEDDING_BATCH_SIZE, len(chunks)),
                    len(chunks),
                )

                for attempt in range(1, MAX_EMBED_RETRIES + 1):
                    try:
                        vectorstore.add_documents(batch)
                        break
                    except Exception as exc:
                        error_text = str(exc)
                        is_quota_error = "RESOURCE_EXHAUSTED" in error_text or "429" in error_text
                        is_network_error = _is_retryable_network_error(error_text)
                        is_readonly_error = _is_readonly_db_error(error_text)

                        if is_readonly_error and rebuild_attempt < 2:
                            logger.warning(
                                "Readonly database detected during embedding. "
                                "Rebuilding vector_db and retrying ingestion."
                            )
                            raise _ReadonlyDatabaseError() from exc

                        if (not is_quota_error and not is_network_error) or attempt == MAX_EMBED_RETRIES:
                            logger.exception("Embedding failed and will not be retried")
                            raise RuntimeError(
                                "Failed while creating embeddings for the uploaded PDF. "
                                "Please retry after a short wait."
                            ) from exc

                        wait_seconds = (
                            _extract_retry_seconds(error_text)
                            if is_quota_error
                            else min(2**attempt, 20)
                        )
                        logger.warning(
                            "Embedding retry in %ss (attempt %d/%d)",
                            wait_seconds,
                            attempt,
                            MAX_EMBED_RETRIES,
                        )
                        time.sleep(wait_seconds)

            logger.info("Vector store created and persisted to %s", VECTOR_DB_PATH)
            return vectorstore

        except _ReadonlyDatabaseError:
            _release_vector_store_handles()
            if VECTOR_DB_PATH.exists():
                _force_remove_tree(VECTOR_DB_PATH)
            vectorstore = Chroma(
                persist_directory=str(VECTOR_DB_PATH),
                embedding_function=embeddings,
                collection_name=COLLECTION_NAME,
            )

    raise RuntimeError("Failed to rebuild vector store after readonly database recovery.")


def ingest_documents(pdf_paths: Optional[Sequence[Path]] = None) -> Optional[Chroma]:
    logger.info("Upload-triggered ingestion started")
    return get_or_create_vector_store(force_clean=True, pdf_paths=pdf_paths)


def has_existing_index() -> bool:
    return VECTOR_DB_PATH.exists() and any(VECTOR_DB_PATH.iterdir())


def load_existing_vector_store() -> Optional[Chroma]:
    if not has_existing_index():
        return None

    logger.info("Loading existing vector store from %s", VECTOR_DB_PATH)
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    return Chroma(
        persist_directory=str(VECTOR_DB_PATH),
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )


def _release_vector_store_handles() -> None:
    global VECTOR_STORE

    if VECTOR_STORE is not None:
        logger.info("Releasing existing in-memory vector store handles")
    VECTOR_STORE = None
    gc.collect()


def _force_remove_tree(path: Path) -> None:
    def _on_rm_error(func, rm_path, _exc_info):
        os.chmod(rm_path, stat.S_IRWXU)
        func(rm_path)

    shutil.rmtree(path, onerror=_on_rm_error)


def _extract_retry_seconds(error_text: str) -> int:
    for pattern in [r"retry in\s+([\d.]+)s", r"'retryDelay':\s*'([\d.]+)s'"]:
        match = re.search(pattern, error_text, flags=re.IGNORECASE)
        if match:
            return max(1, int(float(match.group(1))) + 1)
    return 15


def _is_retryable_network_error(error_text: str) -> bool:
    lowered = error_text.lower()
    retryable_markers = [
        "temporary failure in name resolution",
        "[errno -3]",
        "nameresolutionerror",
        "failed to resolve",
        "connectionerror",
        "max retries exceeded",
    ]
    return any(marker in lowered for marker in retryable_markers)


def _is_readonly_db_error(error_text: str) -> bool:
    lowered = error_text.lower()
    return "readonly database" in lowered or "attempt to write a readonly database" in lowered


def _run_with_retries(func: Callable, operation_name: str):
    for attempt in range(1, NETWORK_MAX_RETRIES + 1):
        try:
            return func()
        except Exception as exc:
            error_text = str(exc)
            is_quota_error = "RESOURCE_EXHAUSTED" in error_text or "429" in error_text
            is_network_error = _is_retryable_network_error(error_text)

            if (not is_quota_error and not is_network_error) or attempt == NETWORK_MAX_RETRIES:
                logger.exception("%s failed", operation_name)
                raise RuntimeError(f"{operation_name} failed: {exc}") from exc

            wait_seconds = (
                _extract_retry_seconds(error_text)
                if is_quota_error
                else min(2**attempt, 20)
            )
            logger.warning(
                "%s retry in %ss (attempt %d/%d)",
                operation_name,
                wait_seconds,
                attempt,
                NETWORK_MAX_RETRIES,
            )
            time.sleep(wait_seconds)


def get_answer(query: str) -> str:
    if VECTOR_STORE is None:
        return "No documents are indexed yet. Upload/process a PDF to start searching."

    logger.info("Processing query: %s", query)
    top_docs = _run_with_retries(
        lambda: VECTOR_STORE.max_marginal_relevance_search(
            query,
            k=15,
            fetch_k=20,
        ),
        operation_name="Document retrieval",
    )
    logger.info("Retrieved %d document chunks", len(top_docs))

    docs_text = "\n\n".join(doc.page_content for doc in top_docs)

    prompt = (
        "You are a professional Knowledge Assistant. Your goal is to provide a clear, "
        "synthesized answer based strictly on the provided document snippets.\n\n"
        "Analyze the Context: Review the provided snippets to find the most relevant "
        "information for the user's query.\n\n"
        "Synthesize: Combine information from multiple snippets into a cohesive response. "
        "Avoid repeating phrases like \"the text says\" or \"according to the snippets\" "
        "unless necessary for clarity.\n\n"
        "Format: Use bullet points, bold text, or numbered lists to make the information "
        "easy to scan.\n\n"
        "Tone: Match the tone of the document (e.g., technical for documentation, "
        "persuasive for ads, factual for reports).\n\n"
        "Gaps: If the provided snippets do not contain enough information to answer the "
        "question accurately, explain what information is missing. Do not use outside knowledge.\n\n"
        f"Document snippets:\n{docs_text}\n\n"
        f"Question:\n{query}"
    )

    response = _run_with_retries(
        lambda: LLM.invoke(prompt),
        operation_name="Answer generation",
    )
    logger.info("Query answered successfully")
    return response.content


def main():
    global VECTOR_STORE
    global IS_INDEX_READY

    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing. Add it to your .env file.")

    logger.info("LLM initialized with model: gemini-2.5-flash")

    if has_existing_index():
        VECTOR_STORE = load_existing_vector_store()
        IS_INDEX_READY = VECTOR_STORE is not None
        logger.info("Backend started with existing indexed knowledge base.")
    else:
        VECTOR_STORE = None
        IS_INDEX_READY = False
        logger.info("Backend running in IDLE mode (no indexed documents).")

    logger.info("Auto-ingestion disabled on backend start.")

    while True:
        user_query = input('Ask a question (or type "exit"): ').strip()

        if user_query.lower() == "exit":
            logger.info("CLI session ended by user")
            break

        if not user_query:
            continue

        if VECTOR_STORE is None:
            print("No documents indexed. Add PDFs to data/ and re-run ingestion.")
            continue

        print("Loading...", end="", flush=True)
        answer = get_answer(user_query)
        print("\r" + " " * 12 + "\r", end="")

        print("-" * 60)
        print("Answer:")
        print(answer)
        print("-" * 60)


if __name__ == "__main__":
    main()
