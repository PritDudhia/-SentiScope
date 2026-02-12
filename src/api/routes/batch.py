"""
SentiScope - Batch & Comparative Analysis Routes
Endpoints for analyzing multiple texts and comparing entities.
"""

import time
from collections import Counter
from fastapi import APIRouter, HTTPException
from loguru import logger

from src.api.schemas import (
    BatchAnalyzeRequest, BatchAnalysisResponse,
    CompareRequest, CompareResponse
)
from src.models.sentiment_analyzer import SentimentAnalyzer
from src.models.emotion_detector import EmotionDetector
from src.models.sarcasm_detector import SarcasmDetector
from src.models.aspect_analyzer import AspectAnalyzer
from src.preprocessing.text_processor import TextProcessor
from src.utils.helpers import generate_analysis_id, timestamp_now

router = APIRouter(prefix="/api/v1", tags=["Batch & Compare"])

text_processor = TextProcessor()
sentiment_analyzer = SentimentAnalyzer()
emotion_detector = EmotionDetector()
sarcasm_detector = SarcasmDetector()
aspect_analyzer = AspectAnalyzer()


@router.post("/batch", response_model=BatchAnalysisResponse)
async def batch_analyze(request: BatchAnalyzeRequest):
    """
    📦 Batch Sentiment Analysis
    
    Analyze multiple texts at once with aggregate statistics.
    Perfect for analyzing customer reviews, survey responses, etc.
    """
    start_time = time.perf_counter()
    batch_id = generate_analysis_id("batch")
    results = []

    for i, text in enumerate(request.texts):
        try:
            features = text_processor.process(text)
            sentiment = sentiment_analyzer.analyze(features.cleaned_text, text_features=features)

            result = {
                "index": i,
                "text": text[:100] + "..." if len(text) > 100 else text,
                "sentiment_score": sentiment.overall_score,
                "sentiment_label": sentiment.label,
                "star_rating": sentiment.star_rating,
            }

            if request.include_emotions:
                emotions = emotion_detector.detect(features.cleaned_text)
                result["primary_emotion"] = emotions.primary_emotion
                result["emotion_category"] = emotions.emotion_category
                result["valence"] = emotions.valence

            if request.include_sarcasm:
                sarcasm = sarcasm_detector.detect(
                    text, features, sentiment.overall_score
                )
                result["is_sarcastic"] = sarcasm.is_sarcastic
                result["sarcasm_score"] = sarcasm.sarcasm_score

            results.append(result)

        except Exception as e:
            logger.error(f"Batch item {i} failed: {e}")
            results.append({
                "index": i,
                "text": text[:100],
                "error": str(e)
            })

    # Compute aggregate statistics
    valid_results = [r for r in results if "error" not in r]
    aggregate = _compute_aggregates(valid_results, request)

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return BatchAnalysisResponse(
        batch_id=batch_id,
        total_texts=len(request.texts),
        results=results,
        aggregate=aggregate,
        processing_time_ms=round(elapsed_ms, 2)
    )


@router.post("/compare", response_model=CompareResponse)
async def compare_entities(request: CompareRequest):
    """
    ⚔️ Comparative Sentiment Analysis
    
    Compare sentiment profiles across different entities (brands, products, etc.).
    
    Example: Compare iPhone vs Samsung reviews to see which performs better
    on different aspects like camera, battery, design.
    """
    start_time = time.perf_counter()

    if len(request.texts) < 2:
        raise HTTPException(status_code=400, detail="Need at least 2 entities to compare")
    if len(request.texts) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 entities for comparison")

    entities = {}
    for entity_name, entity_text in request.texts.items():
        features = text_processor.process(entity_text)
        sentiment = sentiment_analyzer.analyze(features.cleaned_text, text_features=features)
        emotions = emotion_detector.detect(features.cleaned_text)
        aspects = aspect_analyzer.analyze(entity_text, domain=request.domain)
        sarcasm = sarcasm_detector.detect(
            entity_text, features, sentiment.overall_score
        )

        entities[entity_name] = {
            "sentiment_score": sentiment.overall_score,
            "sentiment_label": sentiment.label,
            "star_rating": sentiment.star_rating,
            "primary_emotion": emotions.primary_emotion,
            "emotion_category": emotions.emotion_category,
            "valence": emotions.valence,
            "is_sarcastic": sarcasm.is_sarcastic,
            "aspect_summary": aspects.aspect_summary,
            "strongest_positive": aspects.strongest_positive,
            "strongest_negative": aspects.strongest_negative,
        }

    # Head-to-head comparison
    comparison = _build_comparison(entities)
    winner = _determine_winners(entities)

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return CompareResponse(
        entities=entities,
        comparison=comparison,
        winner=winner,
        processing_time_ms=round(elapsed_ms, 2)
    )


def _compute_aggregates(results: list[dict], request) -> dict:
    """Compute aggregate statistics from batch results."""
    if not results:
        return {"error": "No valid results to aggregate"}

    sentiments = [r["sentiment_score"] for r in results]
    labels = [r["sentiment_label"] for r in results]

    aggregate = {
        "avg_sentiment": round(sum(sentiments) / len(sentiments), 4),
        "min_sentiment": round(min(sentiments), 4),
        "max_sentiment": round(max(sentiments), 4),
        "sentiment_distribution": dict(Counter(labels)),
        "total_analyzed": len(results),
        "positive_count": sum(1 for s in sentiments if s >= 0.6),
        "negative_count": sum(1 for s in sentiments if s < 0.4),
        "neutral_count": sum(1 for s in sentiments if 0.4 <= s < 0.6),
    }

    if request.include_emotions:
        emotions = [r.get("primary_emotion", "unknown") for r in results]
        aggregate["emotion_distribution"] = dict(Counter(emotions))
        aggregate["most_common_emotion"] = Counter(emotions).most_common(1)[0][0]

    if request.include_sarcasm:
        sarcasm_count = sum(1 for r in results if r.get("is_sarcastic", False))
        aggregate["sarcasm_rate"] = round(sarcasm_count / len(results), 4)
        aggregate["sarcastic_count"] = sarcasm_count

    return aggregate


def _build_comparison(entities: dict) -> dict:
    """Build comparison metrics between entities."""
    entity_names = list(entities.keys())
    comparison = {
        "sentiment_ranking": sorted(
            entity_names,
            key=lambda e: entities[e]["sentiment_score"],
            reverse=True
        ),
        "valence_ranking": sorted(
            entity_names,
            key=lambda e: entities[e]["valence"],
            reverse=True
        ),
        "sentiment_spread": round(
            max(entities[e]["sentiment_score"] for e in entity_names) -
            min(entities[e]["sentiment_score"] for e in entity_names),
            4
        ),
    }

    # Aspect-level comparison (which entity wins on each aspect)
    all_aspects = set()
    for entity_data in entities.values():
        all_aspects.update(entity_data["aspect_summary"].keys())

    aspect_comparison = {}
    for aspect in all_aspects:
        aspect_scores = {
            name: data["aspect_summary"].get(aspect, 0.5)
            for name, data in entities.items()
        }
        best = max(aspect_scores, key=aspect_scores.get)
        aspect_comparison[aspect] = {
            "scores": aspect_scores,
            "best": best
        }
    comparison["aspect_comparison"] = aspect_comparison

    return comparison


def _determine_winners(entities: dict) -> dict:
    """Determine which entity wins on various dimensions."""
    names = list(entities.keys())
    return {
        "overall_sentiment": max(names, key=lambda e: entities[e]["sentiment_score"]),
        "emotional_positivity": max(names, key=lambda e: entities[e]["valence"]),
        "most_trusted": min(names, key=lambda e: entities[e].get("is_sarcastic", 0)),
    }
