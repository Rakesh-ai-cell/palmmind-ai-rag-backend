import hashlib
import math
from google import genai
from google.genai import types
from app.core.config import settings

EMBEDDING_MODEL = "gemini-embedding-001"
EMBED_DIM = 64


class _LocalEmbeddings:
    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * EMBED_DIM
        tokens = [t.strip(".,!?;:\"'()[]{}").lower() for t in text.split() if t.strip()]
        if not tokens:
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % EMBED_DIM
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec

    def embed_texts(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(query)


class EmbeddingService:
    def __init__(self, api_key: str | None = None) -> None:
        key = api_key or settings.gemini_api_key
        self._fallback = _LocalEmbeddings()
        self._client = None
        if key and key != "your_gemini_api_key_here":
            try:
                self._client = genai.Client(api_key=key)
            except Exception:
                self._client = None

    def embed_texts(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        if not texts:
            return []
        if self._client is None:
            return self._fallback.embed_texts(texts, task_type=task_type)
        try:
            response = self._client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            vectors = [list(emb.values) for emb in (response.embeddings or []) if emb.values is not None]
            if len(vectors) == len(texts):
                return vectors
        except Exception:
            pass
        return self._fallback.embed_texts(texts, task_type=task_type)

    def embed_query(self, query: str) -> list[float]:
        vectors = self.embed_texts([query], task_type="RETRIEVAL_QUERY")
        if vectors:
            return vectors[0]
        return self._fallback.embed_query(query)
