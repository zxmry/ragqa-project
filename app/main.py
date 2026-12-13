"""
FastAPI entrypoint. Endpoints:
  POST /documents/upload  - upload + ingest a document
  GET  /documents         - list uploaded documents
  DELETE /documents/{id}  - remove a document and its chunks
  POST /query             - ask a question, get an answer, get logged
  GET  /analytics/summary - aggregate stats for the dashboard
  GET  /analytics/logs    - raw query log rows for the dashboard
  GET  /health            - simple liveness check
"""
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import case, func

from app.database import Base, engine, get_db
from app import models, schemas
from app.config import settings
from app.ingestion import extract_text, chunk_text
from app import vectorstore
from app.security import sanitize_query
from app.rag import answer_question

Base.metadata.create_all(bind=engine)

app = FastAPI(title="RAG Document Q&A API", version="1.0.0")

UPLOAD_DIR = Path(settings.UPLOAD_DIR)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents/upload", response_model=schemas.DocumentOut)
async def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)):
    filename = Path(file.filename or "").name  # drop any directory parts ("../../x" -> "x")
    suffix = Path(filename).suffix.lower()
    if suffix not in (".txt", ".md", ".pdf"):
        raise HTTPException(status_code=400, detail="Only .txt, .md, .pdf files are supported.")

    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    data = await file.read(max_bytes + 1)  # never read more than the limit into memory
    if len(data) > max_bytes:
        raise HTTPException(status_code=400, detail=f"File exceeds {settings.MAX_UPLOAD_MB}MB limit.")

    doc = models.Document(filename=filename, num_chunks=0)
    db.add(doc)
    db.flush()  # assigns doc.id
    # Stored under the id, so two uploads with the same name never overwrite each other
    dest_path = UPLOAD_DIR / f"{doc.id}{suffix}"
    dest_path.write_bytes(data)
    doc.stored_path = str(dest_path)

    try:
        chunks = chunk_text(extract_text(str(dest_path)))
    except Exception:
        chunks = []
    if not chunks:
        db.rollback()
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="No readable text found in this file (scanned PDF or corrupt file?).")

    vectorstore.add_chunks(doc.id, filename, chunks)
    doc.num_chunks = len(chunks)
    db.commit()
    db.refresh(doc)
    return doc


@app.get("/documents", response_model=list[schemas.DocumentOut])
def list_documents(db: Session = Depends(get_db)):
    return db.query(models.Document).order_by(models.Document.uploaded_at.desc()).all()


@app.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: int, db: Session = Depends(get_db)):
    doc = db.get(models.Document, doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    vectorstore.delete_document(doc_id)
    if doc.stored_path:
        Path(doc.stored_path).unlink(missing_ok=True)
    db.delete(doc)
    db.commit()


def _cost(in_tok, out_tok):
    return (in_tok * settings.PRICE_INPUT_PER_MTOK + out_tok * settings.PRICE_OUTPUT_PER_MTOK) / 1_000_000


@app.post("/query", response_model=schemas.QueryResponse)
def query(request: schemas.QueryRequest, db: Session = Depends(get_db)):
    question = sanitize_query(request.question)
    result = answer_question(question)

    db.add(models.QueryLog(
        question=question,
        answer=result["answer"],
        latency_ms=result["latency_ms"],
        num_chunks_retrieved=result["num_chunks_retrieved"],
        avg_retrieval_score=result["avg_retrieval_score"],
        input_tokens=result["input_tokens"],
        output_tokens=result["output_tokens"],
        flagged_suspicious=result["flagged_suspicious"],
        error=result["error"],
    ))
    db.commit()  # failed queries are logged too, so the dashboard shows the error rate

    if result["error"]:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {result['error']}")

    return schemas.QueryResponse(
        answer=result["answer"],
        sources=sorted(set(result["sources"])),
        citations=result["citations"],
        passages=result["passages"],
        latency_ms=result["latency_ms"],
        num_chunks_retrieved=result["num_chunks_retrieved"],
        flagged_suspicious=result["flagged_suspicious"],
        input_tokens=result["input_tokens"],
        output_tokens=result["output_tokens"],
        cost_usd=_cost(result["input_tokens"], result["output_tokens"]),
    )


@app.get("/analytics/summary")
def analytics_summary(db: Session = Depends(get_db)):
    q = models.QueryLog
    total_queries, avg_latency, avg_relevance, in_tok, out_tok, flagged, errors = db.query(
        func.count(q.id),
        func.avg(q.latency_ms),
        func.avg(q.avg_retrieval_score),
        func.sum(q.input_tokens),
        func.sum(q.output_tokens),
        func.sum(case((q.flagged_suspicious, 1), else_=0)),
        func.count(q.error),
    ).one()
    in_tok, out_tok = in_tok or 0, out_tok or 0
    cost = _cost(in_tok, out_tok)

    return {
        "total_documents": db.query(func.count(models.Document.id)).scalar() or 0,
        "total_chunks_indexed": vectorstore.count(),
        "total_queries": total_queries,
        "avg_latency_ms": round(avg_latency or 0, 2),
        "avg_retrieval_relevance": round(avg_relevance or 0, 4),
        "total_input_tokens": in_tok,
        "total_output_tokens": out_tok,
        "estimated_cost_usd": round(cost, 6),
        "flagged_queries": flagged or 0,
        "failed_queries": errors,
        "model": settings.LLM_MODEL,
        "llm_configured": bool(settings.ANTHROPIC_API_KEY),
    }


@app.get("/analytics/logs", response_model=list[schemas.QueryLogOut])
def analytics_logs(limit: int = 50, db: Session = Depends(get_db)):
    return (
        db.query(models.QueryLog)
        .order_by(models.QueryLog.created_at.desc())
        .limit(limit)
        .all()
    )
