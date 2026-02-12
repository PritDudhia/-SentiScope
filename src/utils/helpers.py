"""
SentiScope - Utility Functions
Helper functions used across the application.
"""

import hashlib
import time
import uuid
from datetime import datetime, timezone
from functools import wraps
from loguru import logger


def generate_analysis_id(text: str) -> str:
    """Generate a unique analysis ID based on text content and a UUID."""
    content = f"{text}{uuid.uuid4().hex}"
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def timestamp_now() -> str:
    """Get current UTC timestamp in ISO format."""
    return datetime.now(timezone.utc).isoformat()


def truncate_text(text: str, max_length: int = 100) -> str:
    """Truncate text for display/logging purposes."""
    if len(text) <= max_length:
        return text
    return text[:max_length - 3] + "..."


def normalize_score(score: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    """Normalize a score to [0, 1] range."""
    if max_val == min_val:
        return 0.5
    return max(0.0, min(1.0, (score - min_val) / (max_val - min_val)))


def timing_decorator(func):
    """Decorator to measure and log function execution time."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.debug(f"{func.__name__} executed in {elapsed:.3f}s")
        return result

    @wraps(func)
    async def async_wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = await func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.debug(f"{func.__name__} executed in {elapsed:.3f}s")
        return result

    import asyncio
    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    return wrapper


def sentiment_label_from_score(score: float) -> str:
    """Convert a 0-1 sentiment score to a human-readable label."""
    if score >= 0.8:
        return "Very Positive"
    elif score >= 0.6:
        return "Positive"
    elif score >= 0.4:
        return "Neutral"
    elif score >= 0.2:
        return "Negative"
    else:
        return "Very Negative"


def color_for_sentiment(score: float) -> str:
    """Return a hex color for sentiment visualization."""
    if score >= 0.7:
        return "#2ecc71"  # Green
    elif score >= 0.55:
        return "#27ae60"  # Dark Green
    elif score >= 0.45:
        return "#f39c12"  # Orange/Neutral
    elif score >= 0.3:
        return "#e74c3c"  # Red
    else:
        return "#c0392b"  # Dark Red


def build_sentiment_dna(emotion_scores: dict[str, float]) -> list[dict]:
    """
    Generate a 'Sentiment DNA Fingerprint' - a unique emotional signature
    for any text. This creates a visual fingerprint based on the distribution
    of 28 emotions, producing a pattern unique to each text's emotional profile.
    
    Returns a list of dicts with emotion, score, category, and color.
    """
    emotion_colors = {
        'admiration': '#FFD700', 'amusement': '#FF69B4', 'anger': '#FF0000',
        'annoyance': '#FF4500', 'approval': '#32CD32', 'caring': '#FF1493',
        'confusion': '#9370DB', 'curiosity': '#00CED1', 'desire': '#FF6347',
        'disappointment': '#708090', 'disapproval': '#DC143C', 'disgust': '#556B2F',
        'embarrassment': '#DB7093', 'excitement': '#FF8C00', 'fear': '#4B0082',
        'gratitude': '#FFD700', 'grief': '#2F4F4F', 'joy': '#FFFF00',
        'love': '#FF69B4', 'nervousness': '#DDA0DD', 'optimism': '#7CFC00',
        'pride': '#DAA520', 'realization': '#4169E1', 'relief': '#98FB98',
        'remorse': '#696969', 'sadness': '#4682B4', 'surprise': '#FF00FF',
        'neutral': '#C0C0C0'
    }

    positive = {
        'admiration', 'amusement', 'approval', 'caring', 'curiosity',
        'desire', 'excitement', 'gratitude', 'joy', 'love', 'optimism',
        'pride', 'relief'
    }
    negative = {
        'anger', 'annoyance', 'disappointment', 'disapproval', 'disgust',
        'embarrassment', 'fear', 'grief', 'nervousness', 'remorse', 'sadness'
    }

    dna = []
    for emotion, score in sorted(emotion_scores.items(), key=lambda x: -x[1]):
        if emotion in positive:
            category = "positive"
        elif emotion in negative:
            category = "negative"
        else:
            category = "neutral"

        dna.append({
            "emotion": emotion,
            "score": round(score, 4),
            "category": category,
            "color": emotion_colors.get(emotion, '#808080')
        })

    return dna
