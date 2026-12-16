import re
from app.models.schemas import ChunkingStrategy


def _recursive_split(text: str, chunk_size: int, overlap: int, separators: list[str]) -> list[str]:
    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    sep = ""
    for candidate in separators:
        if candidate == "" or candidate in text:
            sep = candidate
            break

    if sep == "":
        pieces = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
    else:
        pieces = text.split(sep)

    remaining_seps = separators[separators.index(sep) + 1 :] if sep in separators else []
    chunks: list[str] = []
    current = ""

    for piece in pieces:
        segment = piece if sep == "" else (piece + sep if current else piece)
        if len(current) + len(segment) <= chunk_size:
            current += segment
        else:
            if current.strip():
                chunks.append(current.strip())
            if len(segment) > chunk_size and remaining_seps:
                chunks.extend(_recursive_split(segment, chunk_size, overlap, remaining_seps))
                current = ""
            else:
                tail = current[-overlap:] if overlap > 0 and current else ""
                current = tail + segment

    if current.strip():
        chunks.append(current.strip())
    return chunks


def _sentence_window_chunks(text: str, window_size: int = 2, step_size: int = 1) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not sentences:
        return []
    if len(sentences) <= window_size:
        return [" ".join(sentences)]

    chunks: list[str] = []
    for idx in range(0, len(sentences), step_size):
        window = sentences[idx : idx + window_size]
        if window:
            chunks.append(" ".join(window))
        if idx + window_size >= len(sentences):
            break
    return chunks


def chunk_text(
    text: str,
    strategy: ChunkingStrategy = "recursive_character",
    chunk_size: int = 800,
    overlap: int = 120,
    window_size: int = 2,
    step_size: int = 1,
) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    if strategy == "recursive_character":
        return _recursive_split(
            cleaned,
            chunk_size=chunk_size,
            overlap=overlap,
            separators=[". ", "? ", "! ", "; ", ", ", " ", ""],
        )
    if strategy == "sentence_window":
        return _sentence_window_chunks(cleaned, window_size=window_size, step_size=step_size)

    raise ValueError(f"Unsupported chunking strategy: {strategy}")
