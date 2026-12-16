import sqlite3
from typing import Any

from app.models.schemas import BookingPayload


class BookingService:
    def create_booking(self, db: sqlite3.Connection, session_id: str, payload: BookingPayload) -> dict[str, Any]:
        notes = payload.notes.strip() if payload.notes else None
        cursor = db.execute(
            """
            INSERT INTO interview_bookings (
                session_id, candidate_name, candidate_email, interview_date, interview_time, notes, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                payload.candidate_name.strip(),
                payload.candidate_email.strip(),
                payload.interview_date.strip(),
                payload.interview_time.strip(),
                notes,
                "confirmed",
            ),
        )
        db.commit()
        row = db.execute("SELECT * FROM interview_bookings WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return dict(row) if row else {}

    def list_bookings(self, db: sqlite3.Connection, session_id: str | None = None) -> list[dict[str, Any]]:
        if session_id:
            rows = db.execute(
                "SELECT * FROM interview_bookings WHERE session_id = ? ORDER BY id DESC",
                (session_id,),
            ).fetchall()
        else:
            rows = db.execute("SELECT * FROM interview_bookings ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]
