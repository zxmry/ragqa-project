"""
Database tables:
- Document: metadata about each uploaded file
- QueryLog: every question asked, the answer, and performance metrics
  (this table is what the analytics dashboard reads from)
"""
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, Text

from app.database import Base


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    num_chunks = Column(Integer, default=0)
    uploaded_at = Column(DateTime, default=datetime.utcnow)


class QueryLog(Base):
    __tablename__ = "query_logs"

    id = Column(Integer, primary_key=True, index=True)
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    latency_ms = Column(Float, nullable=False)
    num_chunks_retrieved = Column(Integer, default=0)
    avg_retrieval_score = Column(Float, default=0.0)
    input_tokens = Column(Integer, default=0)
    output_tokens = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
