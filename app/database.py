"""
Database engine + session setup using SQLAlchemy.
Uses SQLite by default (zero setup) but swapping DATABASE_URL to a
Postgres connection string (e.g. postgresql://user:pass@host/db) works
with no code changes.
"""
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

from app.config import settings

# Ensure the data directory exists for the default SQLite file
os.makedirs(settings.DATA_DIR, exist_ok=True)

connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(settings.DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """FastAPI dependency that yields a DB session and closes it after the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
