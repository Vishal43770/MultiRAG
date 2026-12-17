"""
In-Memory Semantic Cache for Multi-RAG.

Stores recent standalone Q&A responses in RAM with their normalized query
embeddings, a configurable TTL (Time-To-Live), and max-entry eviction.
Automatically invalidated whenever new documents are uploaded.
"""

from dataclasses import dataclass
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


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
    # Single-word queries (e.g., "why?") usually depend on prior turns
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
            # Replace near-identical entry (e.g. after Regenerate) so cache stays fresh
            self._entries = [
                e for e in self._entries
                if not (e.source_filter_key == entry.source_filter_key and float(np.dot(entry.embedding, e.embedding)) >= 0.98)
            ]
            if len(self._entries) >= self.max_entries:
                self._entries.pop(0)
            self._entries.append(entry)

    def invalidate(self) -> int:
        """Clear all cached entries (e.g. after document upload/delete)."""
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            return count

    def size(self) -> int:
        with self._lock:
            self._prune_expired(time.time())
            return len(self._entries)


# Global singleton used by FastAPI endpoints
semantic_cache = InMemorySemanticCache(
    ttl_seconds=3600,
    max_entries=200,
    similarity_threshold=0.92,
)
