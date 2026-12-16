from typing import Literal
from pydantic import BaseModel, Field


ChunkingStrategy = Literal["recursive_character", "sentence_window"]


class DocumentUploadResponse(BaseModel):
    doc_id: str
    filename: str
    chunking_strategy: ChunkingStrategy
    chunk_count: int


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)


class SourceChunk(BaseModel):
    doc_id: str
    filename: str
    chunk_index: int
    score: float
    text: str


class BookingPayload(BaseModel):
    candidate_name: str
    candidate_email: str
    interview_date: str
    interview_time: str
    notes: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[SourceChunk]
    booking_created: BookingPayload | None = None


class BookingResponse(BaseModel):
    id: int
    session_id: str
    candidate_name: str
    candidate_email: str
    interview_date: str
    interview_time: str
    notes: str | None = None
    status: str
