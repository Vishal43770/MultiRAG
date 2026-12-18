"""
Redis-Backed Semantic Cache for Multi-RAG (with In-Memory Fallback).

Stores recent standalone Q&A responses in Redis with their normalized query
embeddings and native Redis TTL (`EX`), falling back to in-memory RAM if Redis
is unavailable. Automatically invalidated whenever new documents are uploaded.
"""

from dataclasses import dataclass
import json
import os
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple
from dotenv import load_dotenv
import numpy as np

try:
    import redis
    REDIS_PKG_AVAILABLE = True
except ImportError:
    REDIS_PKG_AVAILABLE = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

_FOLLOW_UP_PHRASES = {
    "continue",
    "go on",
    "more",
    "explain more",
    "tell me more",
    "elaborate",
    "why",
    "how",
    "what else",
    "next",
    "yes",
    "no",
    "ok",
    "okay",
}


def is_cacheable_query(query: str) -> bool:
    """Return True if the query looks standalone enough to safely cache."""
    cleaned = " ".join(query.strip().lower().split())
    if not cleaned or cleaned in _FOLLOW_UP_PHRASES:
        return False
    if len(cleaned.split()) < 2:
        return False
    return True


def _normalize(vec: List[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


def _filter_key(source_filter: Optional[List[str]]) -> Optional[Tuple[str, ...]]:
    if not source_filter:
        return None
    return tuple(sorted(source_filter))


@dataclass
class CacheEntry:
    query_text: str
    embedding: np.ndarray
    response_text: str
    sources: List[Dict[str, Any]]
    images: List[str]
    model_used: str
    source_filter_key: Optional[Tuple[str, ...]]
    created_at: float


class InMemorySemanticCache:
    """Thread-safe in-memory semantic cache using cosine similarity and TTL."""

    def __init__(
        self,
        ttl_seconds: int = 3600,
        max_entries: int = 200,
        similarity_threshold: float = 0.92,
    ):
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.similarity_threshold = similarity_threshold
        self._entries: List[CacheEntry] = []
        self._lock = threading.Lock()

    def _prune_expired(self, now: float) -> None:
        cutoff = now - self.ttl_seconds
        self._entries = [e for e in self._entries if e.created_at >= cutoff]

    def lookup(
        self,
        query_embedding: List[float],
        source_filter: Optional[List[str]] = None,
    ) -> Optional[Tuple[CacheEntry, float]]:
        """Return (best_entry, similarity) if above threshold and not expired."""
        q_vec = _normalize(query_embedding)
        f_key = _filter_key(source_filter)
        now = time.time()

        with self._lock:
            self._prune_expired(now)
            best_entry: Optional[CacheEntry] = None
            best_sim = -1.0

            for entry in self._entries:
                if entry.source_filter_key != f_key:
                    continue
                sim = float(np.dot(q_vec, entry.embedding))
                if sim > best_sim:
                    best_sim = sim
                    best_entry = entry

            if best_entry is not None and best_sim >= self.similarity_threshold:
                return best_entry, round(best_sim, 4)
            return None

    def store(
        self,
        query_text: str,
        query_embedding: List[float],
        response_text: str,
        sources: List[Dict[str, Any]],
        images: List[str],
        model_used: str,
        source_filter: Optional[List[str]] = None,
    ) -> None:
        """Store a new Q&A entry, evicting expired or oldest entries if full."""
        if not response_text or not response_text.strip():
            return

        now = time.time()
        entry = CacheEntry(
            query_text=query_text,
            embedding=_normalize(query_embedding),
            response_text=response_text,
            sources=list(sources),
            images=list(images),
            model_used=model_used,
            source_filter_key=_filter_key(source_filter),
            created_at=now,
        )

        with self._lock:
            self._prune_expired(now)
            self._entries = [
                e for e in self._entries
                if not (e.source_filter_key == entry.source_filter_key and float(np.dot(entry.embedding, e.embedding)) >= 0.98)
            ]
            if len(self._entries) >= self.max_entries:
                self._entries.pop(0)
            self._entries.append(entry)

    def invalidate(self) -> int:
        """Clear all cached entries."""
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            return count

    def size(self) -> int:
        with self._lock:
            self._prune_expired(time.time())
            return len(self._entries)


class RedisSemanticCache:
    """Redis-backed semantic cache with native TTL and automatic RAM fallback."""

    KEY_PREFIX = "semcache:entry:"

    def __init__(
        self,
        redis_url: str = REDIS_URL,
        ttl_seconds: int = 3600,
        max_entries: int = 200,
        similarity_threshold: float = 0.92,
    ):
        self.redis_url = redis_url
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.similarity_threshold = similarity_threshold
        self._client = None
        self._fallback = InMemorySemanticCache(
            ttl_seconds=ttl_seconds,
            max_entries=max_entries,
            similarity_threshold=similarity_threshold,
        )

    def _get_client(self):
        if not REDIS_PKG_AVAILABLE:
            return None
        if self._client is not None:
            return self._client
        try:
            client = redis.Redis.from_url(self.redis_url, decode_responses=True, socket_timeout=1.5)
            client.ping()
            self._client = client
            return self._client
        except Exception:
            return None

    def _load_entries(self, client) -> List[Tuple[str, CacheEntry]]:
        keys = list(client.scan_iter(match=f"{self.KEY_PREFIX}*"))
        if not keys:
            return []
        raw_values = client.mget(keys)
        results: List[Tuple[str, CacheEntry]] = []
        for key, raw in zip(keys, raw_values):
            if not raw:
                continue
            try:
                data = json.loads(raw)
                f_list = data.get("source_filter")
                entry = CacheEntry(
                    query_text=data["query_text"],
                    embedding=np.asarray(data["embedding"], dtype=np.float32),
                    response_text=data["response_text"],
                    sources=data.get("sources", []),
                    images=data.get("images", []),
                    model_used=data.get("model_used", ""),
                    source_filter_key=tuple(f_list) if f_list else None,
                    created_at=float(data.get("created_at", 0.0)),
                )
                results.append((key, entry))
            except Exception:
                continue
        return results

    def lookup(
        self,
        query_embedding: List[float],
        source_filter: Optional[List[str]] = None,
    ) -> Optional[Tuple[CacheEntry, float]]:
        client = self._get_client()
        if client is None:
            return self._fallback.lookup(query_embedding, source_filter=source_filter)

        try:
            q_vec = _normalize(query_embedding)
            f_key = _filter_key(source_filter)
            best_entry: Optional[CacheEntry] = None
            best_sim = -1.0

            for _, entry in self._load_entries(client):
                if entry.source_filter_key != f_key:
                    continue
                sim = float(np.dot(q_vec, entry.embedding))
                if sim > best_sim:
                    best_sim = sim
                    best_entry = entry

            if best_entry is not None and best_sim >= self.similarity_threshold:
                return best_entry, round(best_sim, 4)
            return None
        except Exception:
            self._client = None
            return self._fallback.lookup(query_embedding, source_filter=source_filter)

    def store(
        self,
        query_text: str,
        query_embedding: List[float],
        response_text: str,
        sources: List[Dict[str, Any]],
        images: List[str],
        model_used: str,
        source_filter: Optional[List[str]] = None,
    ) -> None:
        if not response_text or not response_text.strip():
            return

        client = self._get_client()
        if client is None:
            self._fallback.store(
                query_text, query_embedding, response_text, sources, images, model_used, source_filter
            )
            return

        try:
            norm_vec = _normalize(query_embedding)
            f_key = _filter_key(source_filter)
            now = time.time()

            existing = self._load_entries(client)
            keys_to_delete: List[str] = []
            remaining: List[Tuple[str, CacheEntry]] = []
            for key, entry in existing:
                if entry.source_filter_key == f_key and float(np.dot(norm_vec, entry.embedding)) >= 0.98:
                    keys_to_delete.append(key)
                else:
                    remaining.append((key, entry))

            if len(remaining) >= self.max_entries:
                remaining.sort(key=lambda item: item[1].created_at)
                overflow = len(remaining) - self.max_entries + 1
                keys_to_delete.extend(k for k, _ in remaining[:overflow])

            if keys_to_delete:
                client.delete(*keys_to_delete)

            payload = {
                "query_text": query_text,
                "embedding": norm_vec.tolist(),
                "response_text": response_text,
                "sources": list(sources),
                "images": list(images),
                "model_used": model_used,
                "source_filter": list(f_key) if f_key else None,
                "created_at": now,
            }
            new_key = f"{self.KEY_PREFIX}{uuid.uuid4().hex}"
            client.setex(new_key, self.ttl_seconds, json.dumps(payload))
        except Exception:
            self._client = None
            self._fallback.store(
                query_text, query_embedding, response_text, sources, images, model_used, source_filter
            )

    def invalidate(self) -> int:
        client = self._get_client()
        if client is None:
            return self._fallback.invalidate()
        try:
            keys = list(client.scan_iter(match=f"{self.KEY_PREFIX}*"))
            if keys:
                return int(client.delete(*keys))
            return 0
        except Exception:
            self._client = None
            return self._fallback.invalidate()

    def size(self) -> int:
        client = self._get_client()
        if client is None:
            return self._fallback.size()
        try:
            return len(list(client.scan_iter(match=f"{self.KEY_PREFIX}*")))
        except Exception:
            self._client = None
            return self._fallback.size()


# Global singleton used by FastAPI endpoints
semantic_cache = RedisSemanticCache(
    redis_url=REDIS_URL,
    ttl_seconds=3600,
    max_entries=200,
    similarity_threshold=0.92,
)
