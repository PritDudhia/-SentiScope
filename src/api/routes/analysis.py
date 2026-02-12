"""
SentiScope - Analysis API Routes
Core endpoints for sentiment, emotion, sarcasm, aspect, and explainability analysis.
"""

import time
from fastapi import APIRouter, HTTPException
from loguru import logger
from dataclasses import asdict

from src.api.schemas import (
    AnalyzeRequest, FullAnalysisResponse, SentimentResponse,
    EmotionResponse, SarcasmResponse, AspectResponse, ExplainabilityResponse
)
from src.models.sentiment_analyzer import SentimentAnalyzer
from src.models.emotion_detector import EmotionDetector
from src.models.sarcasm_detector import SarcasmDetector
from src.models.aspect_analyzer import AspectAnalyzer
from src.models.explainer import SentimentExplainer
from src.preprocessing.text_processor import TextProcessor
from src.utils.helpers import generate_analysis_id, timestamp_now

router = APIRouter(prefix="/api/v1", tags=["Analysis"])

# Initialize modules (lazy-loaded models)
text_processor = TextProcessor()
sentiment_analyzer = SentimentAnalyzer()
emotion_detector = EmotionDetector()
sarcasm_detector = SarcasmDetector()
aspect_analyzer = AspectAnalyzer()
explainer = SentimentExplainer()


@router.post("/analyze", response_model=FullAnalysisResponse)
async def analyze_text(request: AnalyzeRequest):
    """
    🔬 Full Multi-Dimensional Sentiment Analysis
    
    Performs comprehensive analysis including:
    - **Sentiment**: 5-star granular scoring with sentence-level breakdown
    - **Emotions**: 28 fine-grained emotions (GoEmotions) with DNA fingerprint
    - **Sarcasm**: Multi-signal sarcasm detection with sentiment adjustment
    - **Aspects**: Per-aspect sentiment (e.g., food: positive, service: negative)
    - **Explainability**: Word-level contribution analysis with counterfactuals
    """
    start_time = time.perf_counter()

    try:
        # Step 1: Preprocess
        text_features = text_processor.process(request.text)
        logger.info(f"Analyzing text ({text_features.word_count} words)")

        # Step 2: Core Sentiment Analysis (contrast-aware)
        sentiment_result = sentiment_analyzer.analyze(
            text_features.cleaned_text,
            sentences=text_processor.extract_sentences(request.text),
            text_features=text_features
        )
        sentiment_shifts = sentiment_analyzer.get_sentiment_shift_points(
            sentiment_result.sentiment_flow
        )

        sentiment_resp = SentimentResponse(
            overall_score=sentiment_result.overall_score,
            label=sentiment_result.label,
            confidence=sentiment_result.confidence,
            star_rating=sentiment_result.star_rating,
            scores_by_star=sentiment_result.scores_by_star,
            sentence_sentiments=sentiment_result.sentence_sentiments,
            sentiment_flow=sentiment_result.sentiment_flow,
            sentiment_shifts=sentiment_shifts
        )

        # Step 3: Emotion Detection (optional)
        emotion_resp = None
        if request.include_emotions:
            emotion_result = emotion_detector.detect(text_features.cleaned_text)
            emotion_resp = EmotionResponse(
                primary_emotion=emotion_result.primary_emotion,
                primary_score=emotion_result.primary_score,
                top_emotions=emotion_result.top_emotions,
                emotion_category=emotion_result.emotion_category,
                emotional_complexity=emotion_result.emotional_complexity,
                valence=emotion_result.valence,
                sentiment_dna=emotion_result.sentiment_dna
            )

        # Step 4: Sarcasm Detection (optional)
        sarcasm_resp = None
        if request.include_sarcasm:
            sarcasm_result = sarcasm_detector.detect(
                request.text,
                text_features=text_features,
                base_sentiment_score=sentiment_result.overall_score
            )
            sarcasm_resp = SarcasmResponse(
                is_sarcastic=sarcasm_result.is_sarcastic,
                sarcasm_score=sarcasm_result.sarcasm_score,
                confidence=sarcasm_result.confidence,
                linguistic_cues=sarcasm_result.linguistic_cues,
                adjusted_sentiment=sarcasm_result.adjusted_sentiment,
                explanation=sarcasm_result.explanation
            )

        # Step 5: Aspect-Based Analysis (optional)
        aspect_resp = None
        if request.include_aspects:
            aspect_result = aspect_analyzer.analyze(request.text, domain=request.domain)
            aspect_resp = AspectResponse(
                aspects=[asdict(a) for a in aspect_result.aspects],
                aspect_summary=aspect_result.aspect_summary,
                strongest_positive=aspect_result.strongest_positive,
                strongest_negative=aspect_result.strongest_negative,
                aspect_count=aspect_result.aspect_count,
                has_mixed_sentiment=aspect_result.has_mixed_sentiment
            )

        # Step 6: Explainability (optional)
        explain_resp = None
        if request.include_explanation:
            explain_result = explainer.explain(text_features.cleaned_text)
            explain_resp = ExplainabilityResponse(
                top_positive_words=explain_result.top_positive_words,
                top_negative_words=explain_result.top_negative_words,
                heatmap_data=explain_result.heatmap_data,
                counterfactuals=explain_result.counterfactuals,
                explanation_summary=explain_result.explanation_summary
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return FullAnalysisResponse(
            analysis_id=generate_analysis_id(request.text),
            timestamp=timestamp_now(),
            input_text=request.text,
            text_features={
                "word_count": text_features.word_count,
                "sentence_count": text_features.sentence_count,
                "exclamation_count": text_features.exclamation_count,
                "question_count": text_features.question_count,
                "caps_ratio": round(text_features.caps_ratio, 4),
                "has_contrast": text_features.has_contrast,
                "emotional_intensity": round(text_features.emotional_intensity, 4),
                "negation_count": text_features.negation_count
            },
            sentiment=sentiment_resp,
            emotions=emotion_resp,
            sarcasm=sarcasm_resp,
            aspects=aspect_resp,
            explainability=explain_resp,
            processing_time_ms=round(elapsed_ms, 2)
        )

    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@router.post("/analyze/sentiment-only")
async def analyze_sentiment_only(request: AnalyzeRequest):
    """Quick sentiment-only analysis (faster)."""
    start_time = time.perf_counter()
    text_features = text_processor.process(request.text)
    result = sentiment_analyzer.analyze(text_features.cleaned_text)
    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return {
        "analysis_id": generate_analysis_id(request.text),
        "score": result.overall_score,
        "label": result.label,
        "confidence": result.confidence,
        "star_rating": result.star_rating,
        "processing_time_ms": round(elapsed_ms, 2)
    }


@router.post("/analyze/emotions-only")
async def analyze_emotions_only(request: AnalyzeRequest):
    """Quick emotion-only analysis."""
    start_time = time.perf_counter()
    text_features = text_processor.process(request.text)
    result = emotion_detector.detect(text_features.cleaned_text)
    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return {
        "analysis_id": generate_analysis_id(request.text),
        "primary_emotion": result.primary_emotion,
        "top_emotions": result.top_emotions,
        "emotion_category": result.emotion_category,
        "valence": result.valence,
        "sentiment_dna": result.sentiment_dna[:10],  # Top 10 for brevity
        "processing_time_ms": round(elapsed_ms, 2)
    }
