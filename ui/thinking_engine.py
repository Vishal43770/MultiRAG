"""
Dynamic Thinking Engine for Multi-RAG UI.
Generates step-by-step reasoning and retrieval traces tailored dynamically to each user query.
"""

from typing import Dict, Any, List, Optional


def build_thinking_step(stage: str, title: str, details: str = "", status: str = "done") -> Dict[str, Any]:
    """Build a structured thinking packet for the UI stream."""
    return {
        "type": "thinking",
        "stage": stage,
        "title": title,
        "details": details,
        "status": status,
    }


def analyze_query_thoughts(user_query: str, is_chit_chat: bool) -> List[Dict[str, Any]]:
    """Produce query understanding and classification thoughts."""
    if is_chit_chat:
        return [
            build_thinking_step(
                stage="intent",
                title="Classified as Conversational Chit-Chat",
                details="Query does not require technical document retrieval. Routing directly to conversational persona.",
                status="done",
            )
        ]

    # Extract high-level topic keywords
    words = [w for w in user_query.split() if len(w) > 3]
    top_keywords = ", ".join(f"'{w}'" for w in words[:4]) or "technical query"

    return [
        build_thinking_step(
            stage="intent",
            title="Classified as Technical RAG Query",
            details=f"Analyzed intent. Extracting search terms for: {top_keywords}",
            status="done",
        )
    ]


def retrieval_thoughts(
    matches: List[Dict[str, Any]],
    vector_count: int,
    bm25_count: int,
    graph_count: int,
    retrieved_images: List[str],
) -> List[Dict[str, Any]]:
    """Generate dynamic retrieval and ranking traces."""
    steps = []

    # 1. Retrieval execution
    engines_used = []
    if vector_count > 0:
        engines_used.append(f"pgvector ({vector_count} chunks)")
    if bm25_count > 0:
        engines_used.append(f"BM25 ({bm25_count} keywords)")
    if graph_count > 0:
        engines_used.append(f"Neo4j ({graph_count} nodes)")

    engine_summary = " + ".join(engines_used) if engines_used else "Tri-Hybrid search"
    steps.append(
        build_thinking_step(
            stage="retrieval",
            title=f"Executed Tri-Hybrid Retrieval: {engine_summary}",
            details=f"Searched indexed knowledge base across dense vectors, sparse keywords, and knowledge graph.",
            status="done",
        )
    )

    # 2. Document Sources & Pages
    if matches:
        sources_summary = []
        for m in matches[:3]:
            page = m.get("metadata", {}).get("page_number")
            page_str = f"Page {page}" if page is not None else "Text"
            score = round(float(m.get("score", 0.0)) * 100)
            sources_summary.append(f"{m.get('source')} ({page_str}, {score}%)")

        steps.append(
            build_thinking_step(
                stage="reranking",
                title=f"Reciprocal Rank Fusion locked onto {len(matches)} top chunks",
                details=" | ".join(sources_summary),
                status="done",
            )
        )

    # 3. Media / Visual Artifacts
    if retrieved_images:
        steps.append(
            build_thinking_step(
                stage="multimodal",
                title=f"Linked {len(retrieved_images)} visual diagram(s)",
                details=", ".join(retrieved_images),
                status="done",
            )
        )

    return steps


def model_thoughts(model_name: str, context_tokens: int) -> Dict[str, Any]:
    """Generate model selection and response preparation thought."""
    return build_thinking_step(
        stage="synthesis",
        title=f"Locked onto verified model: {model_name}",
        details=f"Context assembled ({context_tokens} estimated tokens). Streaming answer...",
        status="done",
    )
