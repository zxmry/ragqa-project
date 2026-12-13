"""
Thin wrapper around ChromaDB so the rest of the app doesn't need to know
about embedding-model details. Chroma's default embedding function
(all-MiniLM-L6-v2, runs locally, no API key needed) is used so the
retrieval half of the system works even without an LLM API key.
"""
import chromadb

from app.config import settings

_client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
# Cosine distance (0 = identical, 1 = unrelated) so `1 - distance` is a meaningful
# relevance score. Chroma's default is squared L2, which made that score meaningless.
_collection = _client.get_or_create_collection(
    name=settings.COLLECTION_NAME, configuration={"hnsw": {"space": "cosine"}}
)


def add_chunks(doc_id: int, filename: str, chunks: list[str]) -> None:
    """Embed and store chunks for one document."""
    if not chunks:
        return
    ids = [f"{doc_id}-{i}" for i in range(len(chunks))]
    metadatas = [{"filename": filename, "doc_id": doc_id, "chunk_index": i} for i in range(len(chunks))]
    _collection.add(documents=chunks, ids=ids, metadatas=metadatas)


def delete_document(doc_id: int) -> None:
    _collection.delete(where={"doc_id": doc_id})


def query(question: str, top_k: int = None) -> dict:
    """
    Retrieve the most relevant chunks for a question.
    Returns documents, metadata, and cosine distances (lower = closer match).
    """
    top_k = top_k or settings.TOP_K
    if _collection.count() == 0:
        return {"documents": [], "metadatas": [], "distances": []}
    results = _collection.query(query_texts=[question], n_results=top_k)
    return {
        "documents": results["documents"][0],
        "metadatas": results["metadatas"][0],
        "distances": results["distances"][0],
    }


def count() -> int:
    return _collection.count()
