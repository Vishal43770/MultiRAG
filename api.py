"""
========================================================================================
🐾 Multi-RAG FastAPI High-Performance Backend
========================================================================================
Features:
1. Full RESTful API for Hybrid RAG:
   - Dense Vector Search (pgvector)
   - Knowledge Graph Traversal (Neo4j Cypher)
   - Guardrails & Prompt Injection Defense
   - Multi-Tier Conversational Memory (Short-Term, Rolling Summary, Long-Term Profile)
   - Score-Driven Dynamic Model Router
2. Endpoints:
   - POST /api/chat                 -> Main RAG Q&A endpoint
   - POST /api/upload               -> Ingest PDF & image documents
   - GET  /api/conversations        -> List user conversation threads
   - POST /api/conversations        -> Create new conversation thread
   - GET  /api/conversations/{id}   -> Fetch conversation messages & summary
   - DELETE /api/conversations/{id} -> Hard delete conversation
   - GET  /api/memories             -> List learned long-term user preferences
   - DELETE /api/memories/{id}      -> Delete specific memory
   - DELETE /api/memories           -> Clear all memories for user
   - GET  /health                   -> Health check & active models info
   - GET  /                         -> Modern interactive web interface
========================================================================================
"""

import os
import re
import sys
import time
import uuid
import json
import shutil
import hashlib
import threading
import traceback
from typing import List, Dict, Any, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from groq import Groq

# Load environment configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

# Import core RAG & Database modules
from embedding import (
    search_chunks,
    init_database,
    get_embedding,
    import_embeddings_to_db,
    get_db_connection,
)
from memory_db import (
    init_memory_database,
    list_conversations,
    get_conversation,
    create_conversation,
    delete_conversation_hard,
    get_conversation_messages,
    list_user_memories,
    delete_user_memory,
    clear_all_user_memories,
    get_conversation_summary,
)
from memory_manager import MemoryManager, ContextManager
from guardrails import validate_query_safety, sanitize_input, is_conversational_query
from model_router import route_query_model, FAST_MODEL, HEAVY_MODEL, VISION_MODEL
from image_handler import process_image_file
from bm25_retriever import BM25Retriever, hybrid_search_rrf
from ui.thinking_engine import analyze_query_thoughts, retrieval_thoughts, model_thoughts
from semantic_cache import semantic_cache, is_cacheable_query

try:
    from reranker import rerank_chunks
    RERANKER_AVAILABLE = True
except ImportError:
    RERANKER_AVAILABLE = False

try:
    from pdf_graph_rag import (
        MultimodalPDFExtractor,
        UnifiedMultimodalChunker,
        FlatKnowledgeGraph,
        search_graph,
    )
    PDF_RAG_AVAILABLE = True
except ImportError:
    PDF_RAG_AVAILABLE = False

# Groq Client Initialization
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing from .env")

groq_client = Groq(api_key=GROQ_API_KEY)


def find_verified_working_groq_model() -> str:
    """Probe Groq models live at startup and lock onto the verified working English model."""
    print("🔍 Probing live Groq API to discover active models on your account...")
    remote_models = []
    try:
        remote_models = [m.id for m in groq_client.models.list().data]
        print(f"📋 Groq returned {len(remote_models)} raw models.")
    except Exception as e:
        print(f"⚠️ Could not list models from Groq: {e}")

    # Exclude non-English / specialized / audio / terms-gated models
    excluded = ["allam", "whisper", "guard", "embed", "orpheus", "canopylabs", "tts", "stt", "vision"]
    valid_chat_models = [m for m in remote_models if not any(x in m.lower() for x in excluded)]

    # Prioritize general-purpose English models
    priority_order = [
        "llama-3.3-70b",
        "llama-3.1-8b",
        "llama-3.1-70b",
        "llama-3.2-3b",
        "llama-3.2-1b",
        "llama-3",
        "llama",
        "qwen",
        "deepseek",
        "mixtral",
        "gemma",
    ]

    sorted_candidates = []
    for prefix in priority_order:
        for m in valid_chat_models:
            if prefix in m.lower() and m not in sorted_candidates:
                sorted_candidates.append(m)
    for m in valid_chat_models:
        if m not in sorted_candidates:
            sorted_candidates.append(m)

    # Test each candidate with a 1-token ping to find which one is actually active & allowed
    for mid in sorted_candidates:
        try:
            groq_client.chat.completions.create(
                model=mid,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=2,
            )
            print(f"🎯 SUCCESS: Locked onto verified active Groq model: '{mid}'")
            return mid
        except Exception as err:
            continue

    fallback = "llama-3.1-8b-instant"
    return fallback


VERIFIED_MODEL = find_verified_working_groq_model()

# Media Directory for Ingested Files
MEDIA_DIR = os.path.join(BASE_DIR, "extracted_media")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
STATIC_DIR = os.path.join(BASE_DIR, "ui", "static")
TEMPLATES_DIR = os.path.join(BASE_DIR, "ui", "templates")
os.makedirs(MEDIA_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)


# ======================================================================================
# Lifespan Management
# ======================================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize PostgreSQL databases on startup
    try:
        init_database(1024)
        init_memory_database()
        print("✅ Databases initialized: 'document_chunks', 'messages', 'user_memories'")
        BM25Retriever.get_instance()
        print("✅ Tri-Hybrid Search Ready: Dense Vector (pgvector) + Sparse BM25 + Neo4j Graph")
    except Exception as e:
        print(f"⚠️ Warning initializing database: {e}")
    yield


app = FastAPI(
    title="Multi-RAG API",
    description="High-Performance Hybrid RAG Engine (Vector + Graph + Multi-Tier Memory)",
    version="2.0.0",
    lifespan=lifespan,
)

# Enable CORS for cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Media & Static Asset Serving (with no-cache for dev to prevent stale JS/CSS)
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request as StarletteRequest

class NoCacheStaticMiddleware(BaseHTTPMiddleware):
    """Force no-cache on all /static/ assets so browsers never serve stale JS/CSS."""
    async def dispatch(self, request: StarletteRequest, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

app.add_middleware(NoCacheStaticMiddleware)

if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if os.path.exists(UPLOAD_DIR):
    app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
if os.path.exists(MEDIA_DIR):
    app.mount("/extracted_media", StaticFiles(directory=MEDIA_DIR), name="extracted_media")


@app.get("/media/{filename}")
async def get_media_file(filename: str):
    """Serve uploaded or extracted media images with caching."""
    clean_name = os.path.basename(filename)
    for folder in [UPLOAD_DIR, MEDIA_DIR]:
        target = os.path.join(folder, clean_name)
        if os.path.exists(target):
            return FileResponse(target)
    raise HTTPException(status_code=404, detail=f"Image file '{clean_name}' not found.")


# ======================================================================================
# Pydantic Schemas
# ======================================================================================

class ChatRequest(BaseModel):
    query: str = Field(..., description="The user question or instruction")
    user_id: str = Field(default="default_user", description="Identifier for user persona/preferences")
    conversation_id: Optional[str] = Field(default=None, description="Conversation session ID (auto-generated if None)")
    similarity_threshold: float = Field(default=0.75, ge=0.0, le=1.0, description="Minimum cosine similarity threshold (fixed at >= 0.75)")
    source_filter: Optional[List[str]] = Field(default=None, description="Restrict retrieval to specific source filenames")
    forced_model: Optional[str] = Field(default=None, description="Pin to a specific model (e.g. 8b, 70b)")
    stream: bool = Field(default=True, description="Enable real-time token streaming")
    bypass_cache: bool = Field(default=False, description="Skip semantic cache lookup (e.g. on regenerate)")


class ChatResponse(BaseModel):
    answer: str
    conversation_id: str
    user_id: str
    model_used: str
    routing_reason: str
    sources: List[Dict[str, Any]]
    images: List[str]
    tokens: Dict[str, int]
    latency_ms: float


class ConversationCreate(BaseModel):
    user_id: str = Field(default="default_user")
    title: Optional[str] = Field(default="New Chat")


# ======================================================================================
# Core Chat Endpoint
# ======================================================================================

_ID_STOP_WORDS = {
    "what", "is", "are", "was", "were", "the", "a", "an", "how", "why",
    "when", "where", "who", "can", "could", "would", "should", "you",
    "tell", "me", "about", "explain", "describe", "give", "show", "in",
    "on", "for", "of", "to", "do", "does", "did", "with", "this", "that",
    "please", "hi", "hello",
}


def _generate_conv_id(query: str, user_id: str) -> str:
    """Create a unique 2-3 word slug ID from the user's first question."""
    words = re.findall(r"[a-zA-Z0-9]+", query.lower())
    meaningful = [w for w in words if w not in _ID_STOP_WORDS]
    chosen = meaningful[:3] if len(meaningful) >= 2 else words[:3]
    base_id = "_".join(chosen)[:40] or f"chat_{str(uuid.uuid4())[:6]}"

    candidate = base_id
    suffix = 2
    while get_conversation(candidate, user_id) is not None:
        candidate = f"{base_id}_{suffix}"
        suffix += 1
    return candidate


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest):
    """
    Main RAG Chat query endpoint:
    1. Validates input through safety guardrails.
    2. Runs hybrid retrieval (pgvector + Neo4j Graph).
    3. Dynamically selects optimal model (8B vs 70B).
    4. Builds context via ContextManager (Memory + RAG).
    5. Returns either real-time SSE token stream (stream=True) or ChatResponse (stream=False).
    """
    start_time = time.perf_counter()
    user_query = sanitize_input(req.query)
    if not req.conversation_id or req.conversation_id == "new_chat":
        conv_id = _generate_conv_id(user_query, req.user_id)
    else:
        conv_id = req.conversation_id

    # 1. Safety Guardrail Validation
    is_safe, safety_msg = validate_query_safety(user_query)
    if not is_safe:
        if req.stream:
            def guardrail_stream():
                meta_event = {
                    "type": "meta",
                    "conversation_id": conv_id,
                    "user_id": req.user_id,
                    "model_used": "Guardrail Intercept",
                    "routing_reason": "Safety policy violation",
                    "sources": [],
                    "images": [],
                }
                yield f"data: {json.dumps(meta_event)}\n\n"
                yield f"data: {json.dumps({'type': 'delta', 'content': safety_msg})}\n\n"
                done_event = {
                    "type": "done",
                    "latency_ms": round((time.perf_counter() - start_time) * 1000, 1),
                    "tokens": {"input": 0, "output": 0, "total": 0},
                }
                yield f"data: {json.dumps(done_event)}\n\n"

            return StreamingResponse(guardrail_stream(), media_type="text/event-stream")

        return ChatResponse(
            answer=safety_msg,
            conversation_id=conv_id,
            user_id=req.user_id,
            model_used="Guardrail Intercept",
            routing_reason="Safety policy violation",
            sources=[],
            images=[],
            tokens={"input": 0, "output": 0, "total": 0},
            latency_ms=round((time.perf_counter() - start_time) * 1000, 1),
        )

    # Initialize Memory Manager for this user & conversation
    memory_manager = MemoryManager(user_id=req.user_id, conversation_id=conv_id)

    # 2. Conversational Intent Check (Bypass RAG for greetings & pleasantries)
    is_chit_chat = is_conversational_query(user_query)
    cacheable_query = (not is_chit_chat) and is_cacheable_query(user_query)
    query_embedding = None

    if cacheable_query:
        query_embedding = get_embedding(user_query, is_query=True)
        cache_hit = None if req.bypass_cache else semantic_cache.lookup(query_embedding, source_filter=req.source_filter)
        if cache_hit is not None:
            cached_entry, cache_sim = cache_hit
            cache_img_urls = [f"/media/{os.path.basename(p)}" for p in cached_entry.images]
            cache_reason = f"Semantic cache hit (similarity: {cache_sim:.3f}) — skipped LLM"

            def persist_cached_turn(cache_thoughts=None, cache_chips=None, cache_meta=None, cache_tokens=None, cache_latency=0.0):
                try:
                    stored_answer = cached_entry.response_text
                    if cached_entry.images:
                        img_md = "\n\n" + "\n".join(
                            [f"![{os.path.basename(p)}](/media/{os.path.basename(p)})" for p in cached_entry.images]
                        )
                        if "/media/" not in stored_answer:
                            stored_answer += img_md
                    assistant_meta = {
                        "query": user_query,
                        "thinking_steps": cache_thoughts or [],
                        "chips": cache_chips or [],
                        "meta": cache_meta or {},
                        "tokens": cache_tokens or {"input": 0, "output": 0, "total": 0},
                        "latency_ms": cache_latency,
                    }
                    memory_manager.record_turn(user_query, stored_answer, assistant_metadata=assistant_meta)
                except Exception as mem_err:
                    print(f"⚠️ Memory record turn error on cache hit: {mem_err}")

            if req.stream:
                def cache_stream_generator():
                    recorded_thoughts = []
                    for thought in analyze_query_thoughts(user_query, False):
                        recorded_thoughts.append(thought)
                        yield f"data: {json.dumps(thought)}\n\n"
                    cache_step = {'type': 'thinking', 'stage': 'cache', 'title': f'Semantic cache hit ({cache_sim:.2f})', 'detail': 'Returning cached answer directly without calling LLM.'}
                    recorded_thoughts.append(cache_step)
                    yield f"data: {json.dumps(cache_step)}\n\n"
                    cache_chips = [{'type': 'cache', 'label': 'Semantic Cache', 'count': f'{cache_sim:.2f} sim'}]
                    yield f"data: {json.dumps({'type': 'chips', 'chips': cache_chips})}\n\n"
                    cache_meta = {'type': 'meta', 'conversation_id': conv_id, 'user_id': req.user_id, 'model_used': 'Semantic Cache', 'routing_reason': cache_reason, 'sources': cached_entry.sources, 'images': cache_img_urls}
                    yield f"data: {json.dumps(cache_meta)}\n\n"
                    yield f"data: {json.dumps({'type': 'delta', 'content': cached_entry.response_text})}\n\n"
                    latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
                    cache_tokens = {'prompt_tokens': 0, 'context_tokens': 0, 'input': 0, 'output': 0, 'total': 0, 'tokens_per_sec': 0}
                    yield f"data: {json.dumps({'type': 'done', 'latency_ms': latency_ms, 'tokens': cache_tokens})}\n\n"
                    threading.Thread(
                        target=persist_cached_turn,
                        args=(recorded_thoughts, cache_chips, cache_meta, cache_tokens, latency_ms),
                        daemon=True,
                    ).start()

                return StreamingResponse(cache_stream_generator(), media_type="text/event-stream")

            persist_cached_turn(
                cache_meta={'conversation_id': conv_id, 'user_id': req.user_id, 'model_used': 'Semantic Cache', 'routing_reason': cache_reason, 'sources': cached_entry.sources, 'images': cache_img_urls},
                cache_latency=round((time.perf_counter() - start_time) * 1000, 1),
            )
            return ChatResponse(
                answer=cached_entry.response_text,
                conversation_id=conv_id,
                user_id=req.user_id,
                model_used="Semantic Cache",
                routing_reason=cache_reason,
                sources=cached_entry.sources,
                images=cache_img_urls,
                tokens={"input": 0, "output": 0, "total": 0},
                latency_ms=round((time.perf_counter() - start_time) * 1000, 1),
            )

    matches = []

    if not is_chit_chat:
        # Tri-Hybrid Retrieval: pgvector Dense + BM25 Sparse Search (RRF) with fixed >= 0.75 floor
        effective_threshold = max(req.similarity_threshold, 0.75)
        candidate_k = 8 if RERANKER_AVAILABLE else 3
        matches = hybrid_search_rrf(
            query=user_query,
            top_k=candidate_k,
            min_score=effective_threshold,
            source_filter=req.source_filter,
        )

        # Fallback with previous turn context for genuine short follow-up questions
        if not matches and not req.source_filter:
            history = get_conversation_messages(conv_id)
            last_user_msgs = [m["content"] for m in history if m["role"] == "user"]
            if last_user_msgs and len(user_query.split()) >= 2:
                expanded = f"{last_user_msgs[-1]} {user_query}"
                matches = hybrid_search_rrf(expanded, top_k=candidate_k, min_score=effective_threshold)

        # Hybrid Retrieval: Neo4j Graph Traversal
        if PDF_RAG_AVAILABLE:
            try:
                graph_matches = search_graph(
                    user_query,
                    top_k=3 if RERANKER_AVAILABLE else 2,
                    source_filter=req.source_filter,
                )
                if graph_matches:
                    existing_ids = {m["id"] for m in matches}
                    for gm in graph_matches:
                        if gm["id"] not in existing_ids:
                            matches.append(gm)
                            existing_ids.add(gm["id"])
            except Exception:
                pass

        # Post-Retrieval Cross-Encoder Reranking
        if RERANKER_AVAILABLE and matches:
            matches = rerank_chunks(user_query, matches, top_k=3)

    # Extract images and build full raw RAG context
    rag_context = ""
    retrieved_images = []
    if matches:
        rag_context = "\n\n---\n\n".join([f"Source: {m['source']}\n{m['text']}" for m in matches])
        for m in matches:
            meta = m.get("metadata", {})
            img_path = meta.get("storage_path") or meta.get("image_path")
            if img_path and os.path.exists(img_path) and img_path not in retrieved_images:
                retrieved_images.append(img_path)
            # Also check if source name itself is an image file in uploads or extracted_media
            source_name = m.get("source", "")
            if source_name.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".gif")):
                for folder in [UPLOAD_DIR, MEDIA_DIR]:
                    cand = os.path.join(folder, source_name)
                    if os.path.exists(cand) and cand not in retrieved_images:
                        retrieved_images.append(cand)

    # 3. Dynamic Model Routing
    selected_model = req.forced_model or VERIFIED_MODEL
    route_reason = f"Active verified model: {selected_model}"

    # 4. Assemble Prompt with Multi-Tier Memory
    if is_chit_chat:
        grounding_rule = (
            "The user sent a greeting or pleasantry. "
            "Respond warmly, naturally, and concisely in English as Multi-RAG. "
            "Welcome them and invite them to ask questions about their technical documents or diagrams. "
            "Do NOT reference or invent document citations."
        ) 
    elif rag_context:
        grounding_rule = (
            "Answer using ONLY the provided [Retrieved Document Knowledge Context] and conversation history. "
            "Do NOT invent or guess any numbers, items, or facts not present in the context."
        )
    else:
        grounding_rule = (
            "No matching document chunks were retrieved for this query. "
            "If the user is asking about a specific document or data, clearly state that details were not found in the documents."
        )

    formatting_rule = (
        "Strict Formatting Rules for Clean, Professional Presentation:\n"
        "1. Never output a giant wall of continuous text.\n"
        "2. Break your response into clear, well-spaced sections with blank lines before every heading (`### `).\n"
        "3. When presenting configurations, properties, limits, fields, or types, ALWAYS organize them into a clean Markdown Table:\n"
        "   | Property / Parameter | Data Type | Limit / Default | Description |\n"
        "   |---|---|---|---|\n"
        "4. For CLI commands or terminal instructions, ALWAYS place each command in its own fenced code block (```bash\ncommand here\n```). Never leave commands un-fenced or as raw bullet points.\n"
        "5. For step-by-step instructions or workflows, use numbered lists (`1. `, `2. `).\n"
        "6. For features or key points, use standard bullet points (`- **Title**: Details`).\n"
        "7. Ensure there are two newlines (`\n\n`) between every paragraph, table, list, or heading.\n"
        "8. Keep your response concise, focused, and complete (under ~650 words) so every table, code block, and list finishes cleanly."
    )

    regen_rule = (
        "\n\nIMPORTANT — REGENERATE REQUEST: The user clicked Regenerate because they want a DIFFERENT answer. "
        "Do NOT repeat or copy the phrasing or structure of your previous response in the conversation history. "
        "Use a fresh explanation style, different examples/analogies, and a different section order while staying "
        "strictly faithful to the provided context."
        if req.bypass_cache
        else ""
    )

    sys_instructions = (
        f"You are Multi-RAG, an expert technical AI assistant with multi-layer conversation memory. "
        f"The user's name is '{req.user_id}'. Always address them naturally when appropriate. "
        f"Always answer in clear, fluent English unless explicitly asked otherwise. "
        f"{grounding_rule}{regen_rule}\n\n"
        f"{formatting_rule}\n\n"
        f"Never call yourself ChatGPT, GPT, or OpenAI. You are Multi-RAG."
    )

    full_messages = ContextManager.build_context(
        memory_manager=memory_manager,
        query=user_query,
        rag_context=rag_context,
        system_base=sys_instructions,
    )

    # Prepare formatted sources for client
    formatted_sources = [
        {
            "id": m.get("id"),
            "source": m.get("source"),
            "page_number": m.get("metadata", {}).get("page_number"),
            "breadcrumb": m.get("metadata", {}).get("breadcrumb"),
            "type": m.get("metadata", {}).get("type", "text"),
            "score": round(float(m.get("score", 0.0)), 4),
            "rerank_score": m.get("rerank_score"),
            "method": m.get("retrieval_method", "vector"),
            "text": m.get("text", "")[:400] + ("..." if len(m.get("text", "")) > 400 else ""),
        }
        for m in matches
    ]
    img_urls = [f"/media/{os.path.basename(p)}" for p in retrieved_images]

    # 5. Real-Time Token Streaming Path (SSE)
    if req.stream:
        def stream_generator():
            recorded_thoughts = []
            # 1. Emit Live Thinking Steps for Query Understanding
            for thought in analyze_query_thoughts(user_query, is_chit_chat):
                recorded_thoughts.append(thought)
                yield f"data: {json.dumps(thought)}\n\n"

            # 2. Emit Live Thinking Steps for Retrieval & Reranking
            if not is_chit_chat:
                v_c = len([m for m in matches if "vector" in m.get("retrieval_method", "")])
                b_c = len([m for m in matches if "bm25" in m.get("retrieval_method", "")])
                g_c = len([m for m in matches if "graph" in m.get("retrieval_method", "")])
                for thought in retrieval_thoughts(
                    matches=matches,
                    vector_count=v_c,
                    bm25_count=b_c,
                    graph_count=g_c,
                    retrieved_images=[os.path.basename(p) for p in retrieved_images]
                ):
                    recorded_thoughts.append(thought)
                    yield f"data: {json.dumps(thought)}\n\n"

                # 3. Emit Dynamic Retrieval Tool Chips
                chips = []
                if v_c > 0:
                    chips.append({"type": "vector", "label": "pgvector", "count": f"{v_c} chunks"})
                if b_c > 0:
                    chips.append({"type": "keyword", "label": "BM25 Keyword", "count": f"{b_c} chunks"})
                if g_c > 0:
                    chips.append({"type": "graph", "label": "Neo4j Graph", "count": f"{g_c} nodes"})
                yield f"data: {json.dumps({'type': 'chips', 'chips': chips})}\n\n"
            else:
                chips = [{"type": "intent", "label": "Conversational Intent", "count": "0 DB queries"}]
                yield f"data: {json.dumps({'type': 'chips', 'chips': chips})}\n\n"

            # 4. Emit Model Routing Thought
            m_thought = model_thoughts(selected_model, len(rag_context.split()))
            recorded_thoughts.append(m_thought)
            yield f"data: {json.dumps(m_thought)}\n\n"

            # 5. Send Context Metadata
            meta_event = {
                "type": "meta",
                "conversation_id": conv_id,
                "user_id": req.user_id,
                "model_used": selected_model,
                "routing_reason": route_reason,
                "sources": formatted_sources,
                "images": img_urls,
            }
            yield f"data: {json.dumps(meta_event)}\n\n"

            accumulated_tokens = []
            active_model = selected_model
            llm_temperature = 0.9 if req.bypass_cache else 0.2
            llm_presence_penalty = 0.5 if req.bypass_cache else 0.0
            try:
                try:
                    stream_res = groq_client.chat.completions.create(
                        model=active_model,
                        messages=full_messages,
                        temperature=llm_temperature,
                        max_tokens=950,
                        frequency_penalty=0.1,
                        presence_penalty=llm_presence_penalty,
                        stream=True,
                    )
                except Exception as model_err:
                    err_str = str(model_err).lower()
                    if "rate_limit" in err_str or "429" in err_str:
                        time.sleep(1.2)
                        stream_res = groq_client.chat.completions.create(
                            model=active_model,
                            messages=full_messages,
                            temperature=llm_temperature,
                            max_tokens=600,
                            frequency_penalty=0.1,
                            presence_penalty=llm_presence_penalty,
                            stream=True,
                        )
                    elif any(k in err_str for k in ["model_not_found", "404", "decommissioned", "model_terms_required"]):
                        active_model = VERIFIED_MODEL
                        stream_res = groq_client.chat.completions.create(
                            model=active_model,
                            messages=full_messages,
                            temperature=llm_temperature,
                            max_tokens=950,
                            frequency_penalty=0.1,
                            presence_penalty=llm_presence_penalty,
                            stream=True,
                        )
                    else:
                        raise model_err

                stream_usage = None
                hit_length_limit = False
                for chunk in stream_res:
                    if hasattr(chunk, "x_groq") and getattr(chunk.x_groq, "usage", None):
                        stream_usage = chunk.x_groq.usage
                    elif getattr(chunk, "usage", None):
                        stream_usage = chunk.usage
                    if chunk.choices:
                        if chunk.choices[0].finish_reason == "length":
                            hit_length_limit = True
                        if chunk.choices[0].delta and chunk.choices[0].delta.content:
                            token_text = chunk.choices[0].delta.content
                            accumulated_tokens.append(token_text)
                            yield f"data: {json.dumps({'type': 'delta', 'content': token_text})}\n\n"

                if hit_length_limit:
                    notice = "\n\n---\n*Output reached the model's per-request token limit. Ask \"continue\" to see the rest.*"
                    accumulated_tokens.append(notice)
                    yield f"data: {json.dumps({'type': 'delta', 'content': notice})}\n\n"

            except Exception as stream_err:
                yield f"data: {json.dumps({'type': 'error', 'detail': str(stream_err)})}\n\n"

            full_answer = "".join(accumulated_tokens)
            latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
            est_context_tokens = int(len(rag_context.split()) * 1.3) if rag_context else 0
            est_all_input = sum(int(len(str(m.get("content", "")).split()) * 1.3) for m in full_messages)
            est_output = max(len(accumulated_tokens), int(len(full_answer.split()) * 1.3))

            if stream_usage:
                input_tokens = int(getattr(stream_usage, "prompt_tokens", est_all_input) or est_all_input)
                output_tokens = int(getattr(stream_usage, "completion_tokens", est_output) or est_output)
                total_tokens = int(getattr(stream_usage, "total_tokens", input_tokens + output_tokens) or (input_tokens + output_tokens))
            else:
                input_tokens = est_all_input
                output_tokens = est_output
                total_tokens = input_tokens + output_tokens

            context_tokens = min(input_tokens, est_context_tokens)
            prompt_tokens = max(0, input_tokens - context_tokens)
            tokens_per_sec = round(output_tokens / max(0.05, latency_ms / 1000.0))

            done_event = {
                "type": "done",
                "latency_ms": latency_ms,
                "tokens": {
                    "prompt_tokens": prompt_tokens,
                    "context_tokens": context_tokens,
                    "input": input_tokens,
                    "output": output_tokens,
                    "total": total_tokens,
                    "tokens_per_sec": tokens_per_sec,
                },
            }
            # Yield done immediately so client receives completion without waiting
            yield f"data: {json.dumps(done_event)}\n\n"

            # 6. Store in semantic cache (if standalone & complete) and record turn
            if cacheable_query and query_embedding is not None and full_answer.strip() and not hit_length_limit:
                semantic_cache.store(
                    query_text=user_query,
                    query_embedding=query_embedding,
                    response_text=full_answer,
                    sources=formatted_sources,
                    images=retrieved_images,
                    model_used=active_model,
                    source_filter=req.source_filter,
                )

            def persist_turn_async():
                try:
                    stored_answer = full_answer
                    if retrieved_images:
                        img_md = "\n\n" + "\n".join([f"![{os.path.basename(p)}](/media/{os.path.basename(p)})" for p in retrieved_images])
                        if "/media/" not in stored_answer:
                            stored_answer += img_md
                    assistant_meta = {
                        "query": user_query,
                        "thinking_steps": recorded_thoughts,
                        "chips": chips,
                        "meta": meta_event,
                        "tokens": done_event["tokens"],
                        "latency_ms": latency_ms,
                    }
                    memory_manager.record_turn(user_query, stored_answer, assistant_metadata=assistant_meta)
                except Exception as mem_err:
                    print(f"⚠️ Memory record turn error in stream background: {mem_err}")

            threading.Thread(target=persist_turn_async, daemon=True).start()

        return StreamingResponse(stream_generator(), media_type="text/event-stream")

    # 6. Synchronous Fallback Path (stream=False)
    llm_temperature = 0.9 if req.bypass_cache else 0.2
    llm_presence_penalty = 0.5 if req.bypass_cache else 0.0
    try:
        try:
            response = groq_client.chat.completions.create(
                model=selected_model,
                messages=full_messages,
                temperature=llm_temperature,
                max_tokens=800,
                frequency_penalty=0.1,
                presence_penalty=llm_presence_penalty,
            )
        except Exception as groq_err:
            err_str = str(groq_err).lower()
            if any(k in err_str for k in ["model_not_found", "404", "decommissioned", "model_terms_required"]):
                selected_model = VERIFIED_MODEL
                response = groq_client.chat.completions.create(
                    model=selected_model,
                    messages=full_messages,
                    temperature=llm_temperature,
                    max_tokens=800,
                    frequency_penalty=0.1,
                    presence_penalty=llm_presence_penalty,
                )
            else:
                raise groq_err

        answer = response.choices[0].message.content or ""
        usage = response.usage
        tokens = {
            "input": usage.prompt_tokens if usage else 0,
            "output": usage.completion_tokens if usage else 0,
            "total": usage.total_tokens if usage else 0,
        }

        if cacheable_query and query_embedding is not None and answer.strip():
            semantic_cache.store(
                query_text=user_query,
                query_embedding=query_embedding,
                response_text=answer,
                sources=formatted_sources,
                images=retrieved_images,
                model_used=selected_model,
                source_filter=req.source_filter,
            )

        try:
            stored_answer = answer
            if retrieved_images:
                img_md = "\n\n" + "\n".join([f"![{os.path.basename(p)}](/media/{os.path.basename(p)})" for p in retrieved_images])
                if "/media/" not in stored_answer:
                    stored_answer += img_md
            assistant_meta = {
                "query": user_query,
                "thinking_steps": [],
                "chips": [],
                "meta": {
                    "conversation_id": conv_id,
                    "user_id": req.user_id,
                    "model_used": selected_model,
                    "routing_reason": route_reason,
                    "sources": formatted_sources,
                    "images": img_urls,
                },
                "tokens": tokens,
                "latency_ms": round((time.perf_counter() - start_time) * 1000, 1),
            }
            memory_manager.record_turn(user_query, stored_answer, assistant_metadata=assistant_meta)
        except Exception as mem_err:
            print(f"⚠️ Memory record turn error: {mem_err}")

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"LLM Inference Error: {e}")

    latency_ms = round((time.perf_counter() - start_time) * 1000, 1)

    return ChatResponse(
        answer=answer,
        conversation_id=conv_id,
        user_id=req.user_id,
        model_used=selected_model,
        routing_reason=route_reason,
        sources=formatted_sources,
        images=img_urls,
        tokens=tokens,
        latency_ms=latency_ms,
    )


# ======================================================================================
# File Ingestion Endpoint (PDF & Images)
# ======================================================================================

@app.post("/api/upload")
async def upload_document(
    file: UploadFile = File(...),
    user_id: str = Form("default_user")
):
    """Upload and ingest a PDF or Image into pgvector and Neo4j with SHA-256 cryptographic data deduplication."""
    ext = os.path.splitext(file.filename)[1].lower()
    allowed_exts = [".pdf", ".png", ".jpg", ".jpeg", ".webp"]
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{ext}'. Allowed: {allowed_exts}"
        )

    # 1. Cryptographic Data Deduplication (SHA-256 on raw document bytes, not filename)
    file_bytes = await file.read()
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS document_hashes (
            file_hash TEXT PRIMARY KEY,
            filename TEXT,
            chunk_count INT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.commit()

    cur.execute("SELECT filename, chunk_count FROM document_hashes WHERE file_hash = %s", (file_hash,))
    existing_entry = cur.fetchone()

    if existing_entry:
        matched_filename, existing_chunks = existing_entry
        cur.close()
        conn.close()
        print(f"🔒 [Cryptographic SHA-256 Match]: Document content matches '{matched_filename}' (Hash: {file_hash[:8]}...). Skipping reprocessing.")
        return {
            "status": "already_indexed",
            "filename": file.filename,
            "matched_existing": matched_filename,
            "chunks_indexed": existing_chunks,
            "file_hash": file_hash[:16],
            "message": f"Document content is already indexed (SHA-256: {file_hash[:8]}...). Ready instantly from database ({existing_chunks} chunks)."
        }

    # Save to disk
    saved_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(saved_path, "wb") as buffer:
        buffer.write(file_bytes)

    indexed_count = 0

    try:
        if ext == ".pdf":
            if not PDF_RAG_AVAILABLE:
                cur.close()
                conn.close()
                raise HTTPException(status_code=500, detail="PDF processing module unavailable.")
            
            extractor = MultimodalPDFExtractor(saved_path)
            chunker = UnifiedMultimodalChunker(chunk_size=1500, overlap=250)
            chunks = chunker.process_document(extractor)

            # Insert into PostgreSQL pgvector
            insert_sql = """
                INSERT INTO document_chunks (id, source, text, embedding, metadata)
                VALUES (%s, %s, %s, %s::vector, %s::jsonb)
                ON CONFLICT (id) DO UPDATE
                SET text = EXCLUDED.text,
                    embedding = EXCLUDED.embedding,
                    metadata = EXCLUDED.metadata;
            """
            for ch in chunks:
                vec = get_embedding(ch["text"], is_query=False)
                meta_json = json.dumps({
                    "type": ch["type"],
                    "page_number": ch["page_number"],
                    "breadcrumb": ch.get("breadcrumb", ""),
                    "urls": ch.get("urls", [])
                })
                cur.execute(insert_sql, (ch["id"], extractor.doc_name, ch["text"], vec, meta_json))
            conn.commit()

            # Insert into Neo4j if available
            try:
                graph = FlatKnowledgeGraph()
                if graph.connect():
                    graph.ingest_chunks(extractor.doc_name, chunks)
                    graph.close()
            except Exception:
                pass

            indexed_count = len(chunks)

        else:
            # Process Image via Vision RAG
            chunks_count = process_image_file(saved_path)
            indexed_count = chunks_count or 1

        # Record cryptographic hash into PostgreSQL
        cur.execute(
            "INSERT INTO document_hashes (file_hash, filename, chunk_count) VALUES (%s, %s, %s) ON CONFLICT (file_hash) DO NOTHING",
            (file_hash, file.filename, indexed_count)
        )
        conn.commit()
        cur.close()
        conn.close()

        # Refresh BM25 index and invalidate semantic cache with newly ingested documents
        try:
            BM25Retriever.get_instance().reload()
        except Exception as bm25_err:
            print(f"⚠️ BM25 reload warning: {bm25_err}")
        semantic_cache.invalidate()

    except Exception as e:
        if not cur.closed:
            cur.close()
        if not conn.closed:
            conn.close()
        raise HTTPException(status_code=500, detail=f"Failed to process document: {e}")

    return {
        "status": "success",
        "filename": file.filename,
        "chunks_indexed": indexed_count,
        "file_hash": file_hash[:16],
        "message": f"Successfully indexed '{file.filename}' into PostgreSQL and Neo4j ({indexed_count} chunks)."
    }


# ======================================================================================
# Conversation Management Endpoints
# ======================================================================================

@app.get("/api/conversations")
def get_user_conversations(user_id: str = Query("default_user")):
    """List all conversation threads for a user."""
    return {"conversations": list_conversations(user_id)}


@app.post("/api/conversations")
def create_new_conversation(data: ConversationCreate):
    """Create a new conversation thread."""
    conv_id = str(uuid.uuid4())[:8]
    create_conversation(conv_id, data.user_id, data.title)
    return {"conversation_id": conv_id, "user_id": data.user_id, "title": data.title}


@app.get("/api/conversations/{conv_id}")
def get_conversation_details(conv_id: str):
    """Fetch all messages and summary for a conversation."""
    messages = get_conversation_messages(conv_id)
    summary_data = get_conversation_summary(conv_id)
    return {
        "conversation_id": conv_id,
        "message_count": len(messages),
        "summary": summary_data.get("summary") if summary_data else None,
        "messages": messages,
    }


@app.delete("/api/conversations/{conv_id}")
def delete_conversation(conv_id: str, user_id: str = Query("default_user")):
    """Hard delete a conversation and purge messages & summary."""
    success = delete_conversation_hard(conv_id, user_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Conversation '{conv_id}' not found.")
    return {"status": "deleted", "conversation_id": conv_id}


# ======================================================================================
# Long-Term User Memories Endpoints
# ======================================================================================

@app.get("/api/memories")
def get_user_memories_endpoint(user_id: str = Query("default_user")):
    """List learned long-term preferences for a user."""
    return {"user_id": user_id, "memories": list_user_memories(user_id)}


@app.delete("/api/memories/{memory_id}")
def delete_single_memory(memory_id: int):
    """Delete a specific user memory by ID."""
    success = delete_user_memory(memory_id)
    if not success:
        raise HTTPException(status_code=404, detail="Memory not found.")
    return {"status": "deleted", "memory_id": memory_id}


@app.delete("/api/memories")
def clear_all_memories(user_id: str = Query("default_user")):
    """Purge all long-term memories for a user."""
    count = clear_all_user_memories(user_id)
    return {"status": "cleared", "deleted_count": count, "user_id": user_id}


# ======================================================================================
# Health Check Endpoint
# ======================================================================================

@app.get("/health")
def health_check():
    """System health check and diagnostic status."""
    pg_status = "ok"
    try:
        conn = get_db_connection()
        conn.close()
    except Exception as e:
        pg_status = f"error: {e}"

    neo4j_status = "offline"
    if PDF_RAG_AVAILABLE:
        try:
            g = FlatKnowledgeGraph()
            if g.connect():
                neo4j_status = "connected"
                g.close()
        except Exception:
            pass

    return {
        "status": "healthy" if pg_status == "ok" else "degraded",
        "retrieval": {
            "mode": "tri-hybrid",
            "vector_pgvector": pg_status,
            "sparse_bm25": "active" if BM25Retriever.get_instance().is_loaded else "offline",
            "graph_neo4j": neo4j_status,
        },
        "models": {
            "fast_model": FAST_MODEL,
            "heavy_model": HEAVY_MODEL,
            "vision_model": VISION_MODEL,
        },
        "version": "2.0.0"
    }


# ======================================================================================
# Built-In Modern Web UI (Dark Theme Single-Page App)
# ======================================================================================

@app.get("/", response_class=FileResponse)
def index_web_app():
    """Serves the modern ChatGPT/Claude-styled interface from templates/index.html with no-cache headers."""
    index_file = os.path.join(TEMPLATES_DIR, "index.html")
    if not os.path.exists(index_file):
        raise HTTPException(status_code=404, detail="Frontend template index.html not found.")
    return FileResponse(
        index_file,
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        }
    )


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    print(f"🚀 Starting Multi-RAG FastAPI on http://localhost:{port}")
    uvicorn.run("api:app", host="0.0.0.0", port=port, reload=True)
