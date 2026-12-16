import os
import sqlite3
from collections.abc import Generator

from app.core.config import settings


def _get_db_path() -> str:
    url = settings.database_url
    if url.startswith("sqlite:///"):
        rel_path = url.removeprefix("sqlite:///")
        return os.path.abspath(rel_path)
    return os.path.abspath("./palmmind_rag.db")


def init_db() -> None:
    db_path = _get_db_path()
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT UNIQUE NOT NULL,
                filename TEXT NOT NULL,
                chunking_strategy TEXT NOT NULL,
                chunk_count INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS interview_bookings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                candidate_name TEXT NOT NULL,
                candidate_email TEXT NOT NULL,
                interview_date TEXT NOT NULL,
                interview_time TEXT NOT NULL,
                notes TEXT,
                status TEXT NOT NULL DEFAULT 'confirmed'
            )
            """
        )
        conn.commit()


def get_db() -> Generator[sqlite3.Connection, None, None]:
    conn = sqlite3.connect(_get_db_path(), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()

