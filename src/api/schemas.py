"""
SentiScope - API Request/Response Schemas
Pydantic models for API validation and documentation.
"""

from pydantic import BaseModel, Field
from datetime import datetime


# ──────────────── Request Schemas ────────────────

class AnalyzeRequest(BaseModel):
    """Request body for single text analysis."""
    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Text to analyze for sentiment",
        examples=["The food was amazing but the service was terribly slow"]
    )
    include_emotions: bool = Field(True, description="Include 28-emotion detection")
    include_sarcasm: bool = Field(True, description="Include sarcasm detection")
    include_aspects: bool = Field(True, description="Include aspect-based analysis")
    include_explanation: bool = Field(True, description="Include XAI word-level explanations")
    domain: str = Field("general", description="Domain hint: 'restaurant', 'product', 'general'")


class BatchAnalyzeRequest(BaseModel):
    """Request body for batch analysis."""
    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of texts to analyze"
    )
    include_emotions: bool = Field(True)
    include_sarcasm: bool = Field(True)
    include_aspects: bool = Field(False, description="Disabled by default in batch for performance")
    domain: str = Field("general")


class CompareRequest(BaseModel):
    """Request body for comparative analysis."""
    texts: dict[str, str] = Field(
        ...,
        description="Named texts to compare: {'brand_a': 'review text', 'brand_b': 'review text'}",
        examples=[{
            "iPhone": "Amazing camera but battery life is disappointing",
            "Samsung": "Great battery and screen, but camera could be better"
        }]
    )
    domain: str = Field("product")


# ──────────────── Response Schemas ────────────────

class SentimentResponse(BaseModel):
    """Sentiment analysis sub-response."""
    overall_score: float = Field(..., description="0-1 scale (0=very negative, 1=very positive)")
    label: str = Field(..., description="Human-readable label")
    confidence: float
    star_rating: int = Field(..., ge=1, le=5)
    scores_by_star: dict[str, float]
    sentence_sentiments: list[dict]
    sentiment_flow: list[float]
    sentiment_shifts: list[dict] = []


class EmotionResponse(BaseModel):
    """Emotion detection sub-response."""
    primary_emotion: str
    primary_score: float
    top_emotions: list[dict]
    emotion_category: str
    emotional_complexity: float
    valence: float
    sentiment_dna: list[dict]


class SarcasmResponse(BaseModel):
    """Sarcasm detection sub-response."""
    is_sarcastic: bool
    sarcasm_score: float
    confidence: float
    linguistic_cues: list[str]
    adjusted_sentiment: float
    explanation: str


class AspectResponse(BaseModel):
    """Aspect-based analysis sub-response."""
    aspects: list[dict]
    aspect_summary: dict[str, float]
    strongest_positive: str | None
    strongest_negative: str | None
    aspect_count: int
    has_mixed_sentiment: bool


class ExplainabilityResponse(BaseModel):
    """XAI sub-response."""
    top_positive_words: list[dict]
    top_negative_words: list[dict]
    heatmap_data: list[dict]
    counterfactuals: list[dict]
    explanation_summary: str


class FullAnalysisResponse(BaseModel):
    """Complete analysis response combining all modules."""
    analysis_id: str
    timestamp: str
    input_text: str
    text_features: dict

    sentiment: SentimentResponse
    emotions: EmotionResponse | None = None
    sarcasm: SarcasmResponse | None = None
    aspects: AspectResponse | None = None
    explainability: ExplainabilityResponse | None = None

    processing_time_ms: float
    model_version: str = "1.0.0"


class BatchAnalysisResponse(BaseModel):
    """Batch analysis response."""
    batch_id: str
    total_texts: int
    results: list[dict]
    aggregate: dict  # Aggregate stats across all texts
    processing_time_ms: float


class CompareResponse(BaseModel):
    """Comparative analysis response."""
    entities: dict[str, dict]     # Per-entity analysis
    comparison: dict               # Head-to-head comparison
    winner: dict                   # Which entity wins on each dimension
    processing_time_ms: float


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    models_loaded: dict[str, bool]
    uptime_seconds: float
