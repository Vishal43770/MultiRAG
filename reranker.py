"""
ONNX Cross-Encoder Reranker for Multi-RAG.

Uses a local quantized MiniLM cross-encoder (`ms-marco-MiniLM-L-6-v2`) via
onnxruntime + tokenizers to score `(query, chunk_text)` pairs jointly after
hybrid retrieval.
"""

import os
from typing import Any, Dict, List, Optional
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RERANKER_DIR = os.path.join(BASE_DIR, "model", "reranker")
MAX_SEQ_LEN = 512

_tokenizer: Optional[Tokenizer] = None
_session: Optional[ort.InferenceSession] = None


def _get_reranker():
    """Lazily load and cache the ONNX cross-encoder model and tokenizer."""
    global _tokenizer, _session
    if _session is not None and _tokenizer is not None:
        return _tokenizer, _session

    tokenizer_path = os.path.join(RERANKER_DIR, "tokenizer.json")
    onnx_path = os.path.join(RERANKER_DIR, "onnx", "model_quantized.onnx")
    if not os.path.exists(onnx_path):
        onnx_path = os.path.join(RERANKER_DIR, "onnx", "model.onnx")

    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(f"Reranker tokenizer not found at: {tokenizer_path}")
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"Reranker ONNX model not found at: {onnx_path}")

    tok = Tokenizer.from_file(tokenizer_path)
    tok.enable_truncation(max_length=MAX_SEQ_LEN)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")

    _tokenizer = tok
    _session = ort.InferenceSession(onnx_path)
    return _tokenizer, _session


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid mapping raw logits to [0, 1]."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def rerank_chunks(
    query: str,
    chunks: List[Dict[str, Any]],
    top_k: int = 3,
    min_score: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Re-score retrieved chunks with the cross-encoder and return the top_k matches.

    Each returned chunk keeps its original fields and gains `rerank_score` (0..1)
    and `rerank_logit`.
    """
    if not chunks or not query.strip():
        return chunks[:top_k]

    tokenizer, session = _get_reranker()
    pairs = [(query, ch.get("text", "") or "") for ch in chunks]
    encodings = tokenizer.encode_batch(pairs)

    input_ids = np.array([enc.ids[:MAX_SEQ_LEN] for enc in encodings], dtype=np.int64)
    attention_mask = np.array([enc.attention_mask[:MAX_SEQ_LEN] for enc in encodings], dtype=np.int64)
    token_type_ids = np.array([enc.type_ids[:MAX_SEQ_LEN] for enc in encodings], dtype=np.int64)

    input_names = {inp.name for inp in session.get_inputs()}
    feeds: Dict[str, np.ndarray] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    if "token_type_ids" in input_names:
        feeds["token_type_ids"] = token_type_ids

    logits = session.run(None, feeds)[0].reshape(-1)
    scores = _sigmoid(logits)

    reranked: List[Dict[str, Any]] = []
    for chunk, logit, prob in zip(chunks, logits, scores):
        prob_val = float(prob)
        if prob_val < min_score:
            continue
        updated = dict(chunk)
        updated["rerank_logit"] = round(float(logit), 4)
        updated["rerank_score"] = round(prob_val, 4)
        reranked.append(updated)

    reranked.sort(key=lambda c: c["rerank_score"], reverse=True)
    return reranked[:top_k]
