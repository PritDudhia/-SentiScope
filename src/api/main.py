"""
SentiScope - FastAPI Application
Main entry point for the API server.

Features:
- RESTful API with automatic OpenAPI documentation
- Multi-dimensional sentiment analysis endpoints
- Batch processing and comparative analysis
- Health monitoring
"""

import time
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from config.settings import get_settings
from src.database.database import init_database, close_database
from src.api.routes import analysis, batch
from src.api.schemas import HealthResponse

settings = get_settings()
start_time = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup/shutdown lifecycle."""
    # Startup
    logger.info(f"🚀 Starting {settings.APP_NAME} v{settings.VERSION}")
    await init_database()
    logger.info("Database initialized")
    yield
    # Shutdown
    await close_database()
    logger.info(f"👋 {settings.APP_NAME} shut down gracefully")


app = FastAPI(
    title="SentiScope - Sentiment Intelligence Platform",
    description="""
## 🔬 Multi-Dimensional Sentiment Intelligence

SentiScope goes beyond basic positive/negative classification to provide:

- **🎯 5-Star Sentiment Analysis** — Granular sentiment scoring with sentence-level breakdown
- **🧠 28-Emotion Detection** — Fine-grained emotions using GoEmotions (admiration, anger, joy, curiosity...)
- **😏 Sarcasm Detection** — Multi-signal sarcasm identification that catches what other systems miss
- **🔍 Aspect-Based Analysis** — Per-aspect sentiment (e.g., "food: great, service: terrible")
- **💡 Explainable AI (XAI)** — Word-level contribution analysis showing WHY the model made its prediction
- **🧬 Sentiment DNA Fingerprint** — Unique emotional signature visualization for any text
- **⚔️ Comparative Analysis** — Compare sentiment profiles across entities
- **📦 Batch Processing** — Analyze hundreds of texts with aggregate statistics

### What Makes This Unique?
Most sentiment systems give you a single score. SentiScope provides a **complete emotional intelligence profile** 
with sarcasm-awareness, aspect granularity, and transparent AI explanations.
    """,
    version=settings.VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(analysis.router)
app.include_router(batch.router)


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": settings.APP_NAME,
        "version": settings.VERSION,
        "description": "Multi-Dimensional Sentiment Intelligence Platform",
        "docs": "/docs",
        "endpoints": {
            "full_analysis": "POST /api/v1/analyze",
            "sentiment_only": "POST /api/v1/analyze/sentiment-only",
            "emotions_only": "POST /api/v1/analyze/emotions-only",
            "batch_analysis": "POST /api/v1/batch",
            "comparative": "POST /api/v1/compare",
            "health": "GET /health"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check with model status."""
    from src.api.routes.analysis import (
        sentiment_analyzer, emotion_detector, sarcasm_detector, explainer
    )

    return HealthResponse(
        status="healthy",
        version=settings.VERSION,
        models_loaded={
            "sentiment_analyzer": sentiment_analyzer._model is not None,
            "emotion_detector": emotion_detector._model is not None,
            "sarcasm_detector": sarcasm_detector._model is not None,
            "explainer": explainer._model is not None,
        },
        uptime_seconds=round(time.time() - start_time, 2)
    )
