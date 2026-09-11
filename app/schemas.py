"""
Pydantic models that define the shape of API requests/responses.
Keeping these separate from the DB models (models.py) is standard practice:
it lets the API contract change independently of the database schema.
"""
from datetime import datetime
from pydantic import BaseModel, Field, ConfigDict


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    latency_ms: float
    num_chunks_retrieved: int


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    num_chunks: int
    uploaded_at: datetime


class QueryLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    question: str
    answer: str
    latency_ms: float
    num_chunks_retrieved: int
    avg_retrieval_score: float
    created_at: datetime
