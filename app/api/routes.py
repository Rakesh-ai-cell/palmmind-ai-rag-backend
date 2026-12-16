import json
import sqlite3
import uuid
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from google import genai
from google.genai import types

from app.core.config import settings
from app.core.database import get_db
from app.models.schemas import (
    BookingPayload,
    BookingResponse,
    ChatRequest,
    ChatResponse,
    ChunkingStrategy,
    DocumentUploadResponse,
)
from app.services.booking_service import BookingService
from app.services.rag_service import RAGService

router = APIRouter()
booking_service = BookingService()


_rag_service_singleton = RAGService()

def get_rag_service() -> RAGService:
    return _rag_service_singleton


def _generate_answer_and_booking(
    query: str,
    context_chunks: list[str],
    history: list[dict[str, str]],
) -> tuple[str, BookingPayload | None]:
    client = genai.Client(api_key=settings.gemini_api_key)
    context_block = "\n\n---\n\n".join(context_chunks) if context_chunks else "No relevant context found."
    history_block = "\n".join(f"{m['role']}: {m['content']}" for m in history) if history else "None"

    prompt = f"""You are a helpful RAG assistant for Palm Mind Technology.
Answer the user's question using the provided context and conversation history.
If the user is requesting to book an interview, extract structured booking details only when candidate_name, candidate_email, interview_date, and interview_time are all explicitly provided; otherwise set booking to null.

Respond strictly as JSON with two keys:
- "answer": string
- "booking": null or {{"candidate_name": str, "candidate_email": str, "interview_date": str, "interview_time": str, "notes": str | null}}

Conversation History:
{history_block}

Retrieved Context:
{context_block}

User Query:
{query}
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    raw_text = (response.text or "").strip()
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return raw_text, None

    answer = str(parsed.get("answer", "")).strip() or "I could not generate a response."
    booking_data = parsed.get("booking")
    if isinstance(booking_data, dict) and all(
        booking_data.get(k) for k in ("candidate_name", "candidate_email", "interview_date", "interview_time")
    ):
        booking_payload = BookingPayload(
            candidate_name=str(booking_data["candidate_name"]),
            candidate_email=str(booking_data["candidate_email"]),
            interview_date=str(booking_data["interview_date"]),
            interview_time=str(booking_data["interview_time"]),
            notes=str(booking_data["notes"]) if booking_data.get("notes") else None,
        )
        return answer, booking_payload

    return answer, None


@router.post("/ingest", response_model=DocumentUploadResponse)
async def ingest_document(
    file: UploadFile = File(...),
    chunking_strategy: ChunkingStrategy = Form(default="recursive_character"),
    db: sqlite3.Connection = Depends(get_db),
    rag_service: RAGService = Depends(get_rag_service),
) -> DocumentUploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    doc_id = str(uuid.uuid4())
    try:
        chunk_count = rag_service.ingest_document(
            doc_id=doc_id,
            filename=file.filename,
            content=content,
            strategy=chunking_strategy,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    db.execute(
        """
        INSERT INTO documents (doc_id, filename, chunking_strategy, chunk_count)
        VALUES (?, ?, ?, ?)
        """,
        (doc_id, file.filename, chunking_strategy, chunk_count),
    )
    db.commit()

    return DocumentUploadResponse(
        doc_id=doc_id,
        filename=file.filename,
        chunking_strategy=chunking_strategy,
        chunk_count=chunk_count,
    )


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    db: sqlite3.Connection = Depends(get_db),
    rag_service: RAGService = Depends(get_rag_service),
) -> ChatResponse:
    try:
        history = rag_service.get_history(session_id=request.session_id)
        sources = rag_service.retrieve(query=request.query, top_k=request.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrieval/memory error: {exc}") from exc

    context_texts = [f"[{s.filename} | chunk {s.chunk_index}] {s.text}" for s in sources]
    try:
        answer, booking_payload = _generate_answer_and_booking(
            query=request.query,
            context_chunks=context_texts,
            history=history,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gemini generation error: {exc}") from exc

    created_booking: BookingPayload | None = None
    if booking_payload is not None:
        booking_service.create_booking(db=db, session_id=request.session_id, payload=booking_payload)
        created_booking = booking_payload

    try:
        rag_service.append_history(session_id=request.session_id, role="user", content=request.query)
        rag_service.append_history(session_id=request.session_id, role="assistant", content=answer)
    except Exception:
        pass

    return ChatResponse(
        session_id=request.session_id,
        answer=answer,
        sources=sources,
        booking_created=created_booking,
    )


@router.get("/bookings", response_model=list[BookingResponse])
def list_bookings(session_id: str | None = None, db: sqlite3.Connection = Depends(get_db)) -> list[BookingResponse]:
    rows = booking_service.list_bookings(db=db, session_id=session_id)
    return [
        BookingResponse(
            id=int(r["id"]),
            session_id=str(r["session_id"]),
            candidate_name=str(r["candidate_name"]),
            candidate_email=str(r["candidate_email"]),
            interview_date=str(r["interview_date"]),
            interview_time=str(r["interview_time"]),
            notes=str(r["notes"]) if r["notes"] is not None else None,
            status=str(r["status"]),
        )
        for r in rows
    ]

