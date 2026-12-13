"""
Turns an uploaded file into a list of text chunks ready for embedding.

Two chunking strategies (compare them with eval/run_eval.py):
- paragraph (default): packs whole paragraphs into chunks, so a fact is never
  split across two chunks unless its paragraph is longer than CHUNK_SIZE
- fixed: sliding character window with overlap
"""
from pathlib import Path

from app.config import settings


def extract_text(file_path: str) -> str:
    """Extract raw text from a supported file type (.txt, .md, .pdf)."""
    suffix = Path(file_path).suffix.lower()

    if suffix in (".txt", ".md"):
        return Path(file_path).read_text(encoding="utf-8", errors="ignore")

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(file_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    raise ValueError(f"Unsupported file type: {suffix}")


def chunk_text(text: str, chunk_size: int = None, overlap: int = None, strategy: str = None) -> list[str]:
    """Split text into chunks. strategy: "paragraph" (default) or "fixed"."""
    chunk_size = chunk_size or settings.CHUNK_SIZE
    overlap = settings.CHUNK_OVERLAP if overlap is None else overlap
    strategy = strategy or settings.CHUNK_STRATEGY
    text = text.strip()
    if not text:
        return []
    if strategy == "fixed":
        return _chunk_fixed(text, chunk_size, overlap)
    return _chunk_paragraphs(text, chunk_size, overlap)


def _chunk_fixed(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Fixed-size character window with overlap. Can cut words and sentences in half."""
    overlap = min(overlap, chunk_size - 1)  # otherwise the window never moves forward
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
    return chunks


def _chunk_paragraphs(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Pack whole paragraphs (split on blank lines) into chunks of up to chunk_size
    characters, so facts aren't cut mid-sentence. A paragraph longer than
    chunk_size falls back to the fixed window.
    """
    chunks, current = [], ""
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        if len(para) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_chunk_fixed(para, chunk_size, overlap))
        elif current and len(current) + 2 + len(para) > chunk_size:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        chunks.append(current)
    return chunks
