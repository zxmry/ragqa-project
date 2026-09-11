"""
FastAPI entrypoint. Endpoints:
  POST /documents/upload  - upload + ingest a document
  GET  /documents         - list uploaded documents
  POST /query             - ask a question, get an answer, get logged
  GET  /analytics/summary - aggregate stats for the dashboard
  GET  /analytics/logs    - raw query log rows for the dashboard
  GET  /health            - simple liveness check
"""
import shutil
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.database import Base, engine, get_db
from app import models, schemas
from app.config import settings
from app.ingestion import extract_text, chunk_text
from app import vectorstore
from app.security import sanitize_query
from app.rag import answer_question

Base.metadata.create_all(bind=engine)

app = FastAPI(title="RAG Document Q&A API", version="1.0.0")

UPLOAD_DIR = Path("./data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents/upload", response_model=schemas.DocumentOut)
async def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)):
    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".txt", ".md", ".pdf"):
        raise HTTPException(status_code=400, detail="Only .txt, .md, .pdf files are supported.")

    dest_path = UPLOAD_DIR / file.filename
    with dest_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    size_mb = dest_path.stat().st_size / (1024 * 1024)
    if size_mb > settings.MAX_UPLOAD_MB:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"File exceeds {settings.MAX_UPLOAD_MB}MB limit.")

    text = extract_text(str(dest_path))
    chunks = chunk_text(text)

    doc = models.Document(filename=file.filename, num_chunks=len(chunks))
    db.add(doc)
    db.commit()
    db.refresh(doc)

    vectorstore.add_chunks(doc.id, file.filename, chunks)

    return doc


@app.get("/documents", response_model=list[schemas.DocumentOut])
def list_documents(db: Session = Depends(get_db)):
    return db.query(models.Document).order_by(models.Document.uploaded_at.desc()).all()


@app.post("/query", response_model=schemas.QueryResponse)
def query(request: schemas.QueryRequest, db: Session = Depends(get_db)):
    question = sanitize_query(request.question)
    result = answer_question(question)

    log = models.QueryLog(
        question=question,
        answer=result["answer"],
        latency_ms=result["latency_ms"],
        num_chunks_retrieved=result["num_chunks_retrieved"],
        avg_retrieval_score=result["avg_retrieval_score"],
        input_tokens=result["input_tokens"],
        output_tokens=result["output_tokens"],
    )
    db.add(log)
    db.commit()

    return schemas.QueryResponse(
        answer=result["answer"],
        sources=list(set(result["sources"])),
        latency_ms=result["latency_ms"],
        num_chunks_retrieved=result["num_chunks_retrieved"],
    )


@app.get("/analytics/summary")
def analytics_summary(db: Session = Depends(get_db)):
    total_queries = db.query(func.count(models.QueryLog.id)).scalar() or 0
    avg_latency = db.query(func.avg(models.QueryLog.latency_ms)).scalar() or 0
    avg_relevance = db.query(func.avg(models.QueryLog.avg_retrieval_score)).scalar() or 0
    total_docs = db.query(func.count(models.Document.id)).scalar() or 0
    total_chunks = vectorstore.count()

    return {
        "total_documents": total_docs,
        "total_chunks_indexed": total_chunks,
        "total_queries": total_queries,
        "avg_latency_ms": round(avg_latency, 2),
        "avg_retrieval_relevance": round(avg_relevance, 4),
    }


@app.get("/analytics/logs", response_model=list[schemas.QueryLogOut])
def analytics_logs(limit: int = 50, db: Session = Depends(get_db)):
    return (
        db.query(models.QueryLog)
        .order_by(models.QueryLog.created_at.desc())
        .limit(limit)
        .all()
    )
