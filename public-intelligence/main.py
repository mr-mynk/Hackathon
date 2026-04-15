"""
AI-Powered Public Intelligence System
======================================
FastAPI backend serving predictions, alerts, and a conversational AI
interface across agriculture, disaster management, and public health.

Run:  uvicorn main:app --reload --port 8000
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import API_HOST, API_PORT
from db.database import init_db
from api.routes import chat, predictions, alerts, data, voice


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: initialize DB and build vector index if missing."""
    init_db()

    from config import VECTOR_STORE_DIR
    if not (VECTOR_STORE_DIR / "faiss.index").exists():
        from rag.vector_store import build_index
        count = build_index()
        print(f"Built FAISS index with {count} chunks")

    yield  # app runs
    # Shutdown: nothing to clean up for SQLite


app = FastAPI(
    title="Public Intelligence System",
    description=(
        "AI-powered predictive intelligence for agriculture, disaster management, "
        "and public health. Provides natural language Q&A, time-series forecasting, "
        "anomaly-based alerting, and domain-specific agents."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)
app.include_router(predictions.router)
app.include_router(alerts.router)
app.include_router(data.router)
app.include_router(voice.router)


@app.get("/", tags=["Health"])
def root():
    return {
        "service": "Public Intelligence System",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "chat": "POST /chat",
            "predictions": {
                "rainfall": "POST /predictions/rainfall",
                "temperature": "POST /predictions/temperature",
                "crop_yield": "POST /predictions/crop-yield",
                "seasonal": "GET /predictions/seasonal/{region}",
            },
            "alerts": {
                "list": "GET /alerts",
                "check": "POST /alerts/check",
                "check_all": "POST /alerts/check-all",
            },
            "data": {
                "weather": "GET /data/weather/{region}",
                "crops": "GET /data/crops/{region}",
                "ingest": "POST /data/ingest/weather",
                "feedback": "POST /data/feedback",
                "regions": "GET /data/regions",
            },
            "voice": {
                "stt": "POST /voice/stt",
                "tts": "POST /voice/tts",
            },
        },
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app", host=API_HOST, port=API_PORT,
        reload=True, reload_excludes=["frontend/*"],
    )
