"""
SentiScope - Database Models
SQLAlchemy ORM models for persisting analysis results.
"""

from datetime import datetime, timezone
from sqlalchemy import Column, Integer, String, Float, Text, DateTime, Boolean, JSON
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """SQLAlchemy declarative base."""
    pass


class AnalysisRecord(Base):
    """Stores each analysis request and its results."""
    __tablename__ = "analysis_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    analysis_id = Column(String(16), unique=True, nullable=False, index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    # Input
    input_text = Column(Text, nullable=False)
    text_length = Column(Integer)

    # Sentiment
    sentiment_score = Column(Float)
    sentiment_label = Column(String(20))
    sentiment_confidence = Column(Float)
    star_rating = Column(Integer)

    # Emotions
    primary_emotion = Column(String(30))
    emotion_category = Column(String(20))
    emotional_complexity = Column(Float)
    valence = Column(Float)
    emotion_scores = Column(JSON)  # Full 28-emotion breakdown

    # Sarcasm
    is_sarcastic = Column(Boolean, default=False)
    sarcasm_score = Column(Float)
    adjusted_sentiment = Column(Float)

    # Aspects
    aspect_count = Column(Integer)
    has_mixed_sentiment = Column(Boolean, default=False)
    aspect_summary = Column(JSON)  # aspect → score mapping

    # Meta
    processing_time_ms = Column(Float)
    model_version = Column(String(20), default="1.0.0")

    def __repr__(self):
        return f"<AnalysisRecord(id={self.analysis_id}, sentiment={self.sentiment_label})>"


class BatchRecord(Base):
    """Stores batch analysis jobs."""
    __tablename__ = "batch_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    batch_id = Column(String(16), unique=True, nullable=False, index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    total_texts = Column(Integer)
    completed_texts = Column(Integer, default=0)
    status = Column(String(20), default="pending")  # pending, processing, completed, failed

    avg_sentiment = Column(Float)
    avg_sarcasm_rate = Column(Float)
    most_common_emotion = Column(String(30))

    results = Column(JSON)  # List of analysis_ids
