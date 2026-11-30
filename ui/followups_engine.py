"""
Dynamic Follow-up Suggestion Engine for Multi-RAG UI.
Generates 2 to 3 logical, high-value next questions based on the current context and answer.
100% Deterministic & Instant: Zero LLM calls to prevent burning OTPM token limits.
"""

from typing import List, Optional
from groq import Groq


def generate_followup_suggestions(
    groq_client: Optional[Groq] = None,
    model_name: Optional[str] = None,
    query: str = "",
    answer: str = "",
    timeout_sec: float = 0.0,
) -> List[str]:
    """
    Generate 2 to 3 concise, highly relevant follow-up questions deterministically.
    Consumes 0 LLM tokens and executes in sub-millisecond time.
    """
    combined = f"{query.lower()} {answer[:500].lower()}"

    if "compile" in combined or "joule" in combined or ".daar" in combined:
        if "flag" in combined or "option" in combined or "batch" in combined:
            return [
                "What does the --hide-warnings flag do?",
                "What is the default batch size for compilation?",
                "Where is the output .daar package saved?",
            ]
        elif "story" in combined or "example" in combined or "step" in combined:
            return [
                "Show the exact command-line syntax for compilation.",
                "What common errors occur during Joule compilation?",
                "How do I link external capabilities in Joule?",
            ]
        else:
            return [
                "Can you provide a step-by-step example?",
                "What are the mandatory compiler flags?",
                "How do I troubleshoot failed compilation builds?",
            ]

    elif "agent" in combined or "yaml" in combined or "property" in combined or "limit" in combined:
        return [
            "What is the maximum file size for agent YAML?",
            "Which models are allowed in the base_model field?",
            "Show an example of configuring additional_context.",
        ]

    elif "postgres" in combined or "vector" in combined or "pgvector" in combined:
        return [
            "How does pgvector perform cosine similarity search?",
            "What index type is used for fast vector search (HNSW/IVFFlat)?",
            "Show me the database schema for document chunks.",
        ]

    elif "neo4j" in combined or "graph" in combined or "cypher" in combined:
        return [
            "What node types and relationships are stored in Neo4j?",
            "How does graph traversal complement vector search?",
            "Show a Cypher query for related document entities.",
        ]

    elif "image" in combined or "diagram" in combined or "visual" in combined or "picture" in combined:
        return [
            "How are extracted images stored and referenced in the UI?",
            "Which vision models are supported for image QA?",
            "Can Multi-RAG extract text from diagrams via OCR?",
        ]

    elif "memory" in combined or "summary" in combined or "history" in combined:
        return [
            "How does rolling conversation memory compaction work?",
            "Where are user memories stored in PostgreSQL?",
            "How can I delete or reset conversation history?",
        ]

    elif "hash" in combined or "dedup" in combined or "crypto" in combined or "upload" in combined:
        return [
            "How does SHA-256 prevent redundant document indexing?",
            "What file formats are supported for upload?",
            "What happens if I upload an updated version of a file?",
        ]

    elif "error" in combined or "fail" in combined or "troubleshoot" in combined:
        return [
            "What are the typical recovery steps for this error?",
            "How do I inspect backend server logs?",
            "Can I retry with a lower temperature or smaller chunk size?",
        ]

    else:
        return [
            "Can you provide a step-by-step example?",
            "What are the key configuration options?",
            "Are there related architectural diagrams or docs?",
        ]
