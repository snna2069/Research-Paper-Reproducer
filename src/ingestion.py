"""
PaperIngestion Module

Loads a research paper PDF, chunks the text, embeds it,
and stores it in a FAISS vector store for RAG retrieval.
"""

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from pathlib import Path


def load_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF file using PyMuPDF."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    with pymupdf.open(str(path)) as doc:
        pages = [page.get_text() for page in doc]

    text = "\n\n".join(pages).strip()
    if not text:
        raise ValueError(
            f"No extractable text found in PDF '{pdf_path}'. "
            "The paper may be scanned and require OCR."
        )
    return text


def chunk_text(
    text: str, chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[Document]:
    """Split extracted text into overlapping chunks for embedding."""
    if not text.strip():
        raise ValueError("Cannot chunk an empty paper.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.create_documents([text])


def build_vector_store(
    chunks: list[Document], embeddings: Embeddings
) -> FAISS:
    """Embed document chunks and store in a FAISS vector store."""
    return FAISS.from_documents(chunks, embeddings)


def ingest_paper(
    pdf_path: str, embeddings: Embeddings
) -> tuple[FAISS, str]:
    """
    Full ingestion pipeline: PDF -> text -> chunks -> FAISS vector store.

    Returns:
        Tuple of (vector_store, raw_text)
    """
    print(f"  Loading PDF: {pdf_path}")
    raw_text = load_pdf(pdf_path)
    print(f"  Extracted {len(raw_text):,} characters from PDF")

    chunks = chunk_text(raw_text)
    print(f"  Split into {len(chunks)} chunks")

    vector_store = build_vector_store(chunks, embeddings)
    print(f"  Built FAISS vector store with {len(chunks)} vectors")

    return vector_store, raw_text
