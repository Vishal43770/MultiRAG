"""
========================================================================================
Multi-RAG FastAPI Server Entry Point
(Replaced Streamlit with FastAPI)
========================================================================================
Run with:
    uvicorn api:app --reload --port 8000
Or:
    python app.py
========================================================================================
"""

import os
import uvicorn
from api import app

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    print(f"🚀 Starting Multi-RAG FastAPI server on http://localhost:{port}")
    uvicorn.run("api:app", host="0.0.0.0", port=port, reload=True)
