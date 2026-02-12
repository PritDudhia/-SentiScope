"""
SentiScope - Configuration Settings
Centralized configuration management using Pydantic Settings.
"""

from pathlib import Path
from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # App
    APP_NAME: str = "SentiScope"
    APP_ENV: str = "development"
    DEBUG: bool = True
    VERSION: str = "1.0.0"

    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # Database
    DATABASE_URL: str = "sqlite+aiosqlite:///./sentiscope.db"

    # HuggingFace Models (auto-downloaded on first run)
    SENTIMENT_MODEL: str = "nlptown/bert-base-multilingual-uncased-sentiment"
    EMOTION_MODEL: str = "SamLowe/roberta-base-go_emotions"
    SARCASM_MODEL: str = "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis"

    # Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    MODEL_CACHE_DIR: Path = BASE_DIR / "model_cache"

    # Analysis Limits
    MAX_TEXT_LENGTH: int = 5000
    MAX_BATCH_SIZE: int = 100
    CONFIDENCE_THRESHOLD: float = 0.6

    # Dashboard
    STREAMLIT_PORT: int = 8501

    # Emotion Labels (GoEmotions - 28 emotions)
    EMOTION_LABELS: list[str] = [
        "admiration", "amusement", "anger", "annoyance", "approval",
        "caring", "confusion", "curiosity", "desire", "disappointment",
        "disapproval", "disgust", "embarrassment", "excitement", "fear",
        "gratitude", "grief", "joy", "love", "nervousness",
        "optimism", "pride", "realization", "relief", "remorse",
        "sadness", "surprise", "neutral"
    ]

    # Emotion to Category Mapping
    POSITIVE_EMOTIONS: list[str] = [
        "admiration", "amusement", "approval", "caring", "curiosity",
        "desire", "excitement", "gratitude", "joy", "love",
        "optimism", "pride", "relief"
    ]
    NEGATIVE_EMOTIONS: list[str] = [
        "anger", "annoyance", "disappointment", "disapproval", "disgust",
        "embarrassment", "fear", "grief", "nervousness", "remorse", "sadness"
    ]
    NEUTRAL_EMOTIONS: list[str] = [
        "confusion", "realization", "surprise", "neutral"
    ]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """Cached settings instance - singleton pattern."""
    return Settings()
