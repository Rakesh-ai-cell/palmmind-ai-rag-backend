import io
import json
import math
import re
import uuid
from typing import Any

import redis
from google import genai
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.core.config import settings
from app.models.schemas import ChunkingStrategy, SourceChunk


class _LocalEmbeddings:
    def __init__(self, api_key: str, dim: int = 768) -> None:
        self._client = genai.Client(api_key=api_key)
        self._dim = dim

    def _fallback_vec(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = re.findall(r"\w+", text.lower())
        if not tokens:
            return vec
        for tok in tokens:
            idx = hash(tok) % self._dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            try:
                res = self._client.models.embed_content(
                    model="text-embedding-004",
                    contents=text,
                )
                emb = res.embeddings[0].values
                if emb:
                    vectors.append([float(x) for x in emb])
                    continue
            except Exception:
                pass
            vectors.append(self._fallback_vec(text))
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self.embed_documents([query])[0]


class RAGService:
    def __init__(self) -> None:
        self._collection = settings.qdrant_collection
        self._embeddings = _LocalEmbeddings(api_key=settings.gemini_api_key)
        self._memory_vectors: list[dict[str, Any]] = []
        self._memory_history: dict[str, list[str]] = {}
        self._qdrant: QdrantClient | None = None
        self._redis: redis.Redis | None = None

        try:
            client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port, timeout=1.0)
            client.get_collections()
            self._qdrant = client
        except Exception:
            self._qdrant = None

        try:
            r_client = redis.Redis(
                host=settings.redis_host,
                port=settings.redis_port,
                decode_responses=True,
                socket_connect_timeout=1.0,
            )
            r_client.ping()
            self._redis = r_client
        except Exception:
            self._redis = None

    def _extract_text(self, filename: str, content: bytes) -> str:
        lower = filename.lower()
        if lower.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(content))
            return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
        if lower.endswith((".txt", ".md", ".csv", ".json", ".py", ".log")):
            return content.decode("utf-8", errors="ignore")
        return content.decode("utf-8", errors="ignore")

    def _chunk_text(self, text: str, strategy: ChunkingStrategy) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []
        if strategy == "sentence":
            parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
            return parts or [cleaned]
        chunk_size = 500
        overlap = 50
        step = max(1, chunk_size - overlap)
        return [cleaned[i : i + chunk_size] for i in range(0, len(cleaned), step)]

    def ingest_document(
        self,
        doc_id: str,
        filename: str,
        content: bytes,
        strategy: ChunkingStrategy,
    ) -> int:
        text = self._extract_text(filename=filename, content=content)
        chunks = self._chunk_text(text=text, strategy=strategy)
        if not chunks:
            raise ValueError("No readable text found in document")

        vectors = self._embeddings.embed_documents(chunks)
        if self._qdrant is not None:
            try:
                existing = [c.name for c in self._qdrant.get_collections().collections]
                if self._collection not in existing:
                    self._qdrant.create_collection(
                        collection_name=self._collection,
                        vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
                    )
                points = [
                    PointStruct(
                        id=str(uuid.uuid4()),
                        vector=vec,
                        payload={
                            "doc_id": doc_id,
                            "filename": filename,
                            "chunking_strategy": strategy,
                            "chunk_index": idx,
                            "text": chunk,
                        },
                    )
                    for idx, (chunk, vec) in enumerate(zip(chunks, vectors))
                ]
                self._qdrant.upsert(collection_name=self._collection, points=points)
                return len(points)
            except Exception:
                self._qdrant = None

        for idx, (chunk, vec) in enumerate(zip(chunks, vectors)):
            self._memory_vectors.append(
                {
                    "vector": vec,
                    "payload": {
                        "doc_id": doc_id,
                        "filename": filename,
                        "chunking_strategy": strategy,
                        "chunk_index": idx,
                        "text": chunk,
                    },
                }
            )
        return len(chunks)

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(y * y for y in b)) or 1.0
        return dot / (na * nb)

    def retrieve(self, query: str, top_k: int = 4) -> list[SourceChunk]:
        query_vector = self._embeddings.embed_query(query)
        sources: list[SourceChunk] = []

        if self._qdrant is not None:
            try:
                collections = [c.name for c in self._qdrant.get_collections().collections]
                if self._collection not in collections:
                    return []
                results = self._qdrant.search(
                    collection_name=self._collection,
                    query_vector=query_vector,
                    limit=top_k,
                )
                for point in results:
                    payload = point.payload or {}
                    sources.append(
                        SourceChunk(
                            doc_id=str(payload.get("doc_id", "")),
                            filename=str(payload.get("filename", "")),
                            chunk_index=int(payload.get("chunk_index", 0)),
                            score=float(point.score or 0.0),
                            text=str(payload.get("text", "")),
                        )
                    )
                return sources
            except Exception:
                self._qdrant = None

        scored: list[tuple[float, dict[str, Any]]] = []
        for item in self._memory_vectors:
            score = self._cosine(query_vector, item["vector"])
            scored.append((score, item["payload"]))
        scored.sort(key=lambda pair: pair[0], reverse=True)

        for score, payload in scored[:top_k]:
            sources.append(
                SourceChunk(
                    doc_id=str(payload.get("doc_id", "")),
                    filename=str(payload.get("filename", "")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    score=float(score),
                    text=str(payload.get("text", "")),
                )
            )
        return sources

    def get_history(self, session_id: str, limit: int = 10) -> list[dict[str, str]]:
        key = f"chat:history:{session_id}"
        if self._redis is not None:
            try:
                raw_items = self._redis.lrange(key, -limit, -1)
                history: list[dict[str, str]] = []
                for item in raw_items:
                    parsed = json.loads(item)
                    history.append({"role": str(parsed.get("role", "user")), "content": str(parsed.get("content", ""))})
                return history
            except Exception:
                self._redis = None

        raw_items = self._memory_history.get(key, [])[-limit:]
        history = []
        for item in raw_items:
            parsed = json.loads(item)
            history.append({"role": str(parsed.get("role", "user")), "content": str(parsed.get("content", ""))})
        return history

    def append_history(self, session_id: str, role: str, content: str, ttl_seconds: int = 86400) -> None:
        key = f"chat:history:{session_id}"
        payload = json.dumps({"role": role, "content": content})
        if self._redis is not None:
            try:
                self._redis.rpush(key, payload)
                self._redis.expire(key, ttl_seconds)
                return
            except Exception:
                self._redis = None

        self._memory_history.setdefault(key, []).append(payload)