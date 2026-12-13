"""
Basic input-safety checks.

Important to be honest about scope: this is NOT a bulletproof prompt-injection
defense (no open-source system fully solves that yet). What it does do:
  1. Enforces length limits so the query can't blow up cost/latency.
  2. Strips control characters and null bytes.
  3. Flags a small set of common injection patterns (e.g. "ignore previous
     instructions") so they can be logged/blocked rather than silently
     passed straight into the LLM context.

Retrieved document text is sent to Claude as `search_result` blocks (see rag.py),
which keeps "data to read" separate from "instructions to follow".
"""
import re
from fastapi import HTTPException

from app.config import settings

_SUSPICIOUS_PATTERNS = [
    r"ignore (all|any|previous|the above)? ?instructions",
    r"disregard (all|any|previous|the above)? ?instructions",
    r"you are now",
    r"system prompt",
    r"reveal your (prompt|instructions)",
    r"act as (if|though)",
]

_COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in _SUSPICIOUS_PATTERNS]


def sanitize_query(raw: str) -> str:
    """Clean and validate a user question before it touches the pipeline."""
    if not raw or not raw.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if len(raw) > settings.MAX_QUERY_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Question exceeds max length of {settings.MAX_QUERY_LENGTH} characters.",
        )

    # Strip null bytes and non-printable control characters
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", raw).strip()

    return cleaned


def flag_suspicious(text: str) -> bool:
    """Returns True if the text matches a known injection pattern."""
    return any(p.search(text) for p in _COMPILED_PATTERNS)
