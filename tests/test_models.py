"""
SentiScope - Test Suite: Sentiment Analysis Models
Tests for sentiment analyzer, emotion detector, and sarcasm detector.
Note: These tests require model downloads on first run.
"""

import pytest
from unittest.mock import MagicMock, patch
import numpy as np


class TestSentimentAnalyzerUnit:
    """Unit tests for SentimentAnalyzer (mocked model)."""

    def test_stars_to_score_very_positive(self):
        from src.models.sentiment_analyzer import SentimentAnalyzer
        analyzer = SentimentAnalyzer()
        # All probability on 5 stars
        probs = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
        assert analyzer._stars_to_score(probs) == 1.0

    def test_stars_to_score_very_negative(self):
        from src.models.sentiment_analyzer import SentimentAnalyzer
        analyzer = SentimentAnalyzer()
        # All probability on 1 star
        probs = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        assert analyzer._stars_to_score(probs) == 0.0

    def test_stars_to_score_neutral(self):
        from src.models.sentiment_analyzer import SentimentAnalyzer
        analyzer = SentimentAnalyzer()
        # All probability on 3 stars
        probs = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
        assert analyzer._stars_to_score(probs) == 0.5

    def test_sentiment_shift_detection(self):
        from src.models.sentiment_analyzer import SentimentAnalyzer
        analyzer = SentimentAnalyzer()
        flow = [0.8, 0.7, 0.3, 0.2]  # Big drop in middle
        shifts = analyzer.get_sentiment_shift_points(flow, threshold=0.2)
        assert len(shifts) >= 1
        assert shifts[0]["direction"] == "negative_shift"

    def test_no_shifts_in_stable_flow(self):
        from src.models.sentiment_analyzer import SentimentAnalyzer
        analyzer = SentimentAnalyzer()
        flow = [0.6, 0.62, 0.61, 0.63]  # Stable
        shifts = analyzer.get_sentiment_shift_points(flow, threshold=0.2)
        assert len(shifts) == 0


class TestEmotionDetectorUnit:
    """Unit tests for EmotionDetector."""

    def test_complexity_uniform_distribution(self):
        from src.models.emotion_detector import EmotionDetector
        detector = EmotionDetector()
        # Uniform distribution = maximum complexity
        uniform = np.ones(28) / 28
        complexity = detector._calculate_complexity(uniform)
        assert complexity > 0.95  # Should be near 1.0

    def test_complexity_single_emotion(self):
        from src.models.emotion_detector import EmotionDetector
        detector = EmotionDetector()
        # One dominant emotion = low complexity
        concentrated = np.zeros(28)
        concentrated[0] = 1.0
        complexity = detector._calculate_complexity(concentrated)
        assert complexity < 0.1  # Should be near 0.0

    def test_valence_all_positive(self):
        from src.models.emotion_detector import EmotionDetector
        detector = EmotionDetector()
        scores = {e: 0.0 for e in detector.emotion_labels}
        scores['joy'] = 0.9
        scores['love'] = 0.8
        valence = detector._calculate_valence(scores)
        assert valence > 0  # Should be positive

    def test_valence_all_negative(self):
        from src.models.emotion_detector import EmotionDetector
        detector = EmotionDetector()
        scores = {e: 0.0 for e in detector.emotion_labels}
        scores['anger'] = 0.9
        scores['sadness'] = 0.8
        valence = detector._calculate_valence(scores)
        assert valence < 0  # Should be negative

    def test_categorize_positive(self):
        from src.models.emotion_detector import EmotionDetector
        detector = EmotionDetector()
        scores = {e: 0.01 for e in detector.emotion_labels}
        scores['joy'] = 0.9
        scores['love'] = 0.8
        category = detector._categorize_emotions(scores)
        assert category == "positive"


class TestSarcasmDetectorUnit:
    """Unit tests for SarcasmDetector."""

    def test_pattern_detection_oh_great(self):
        from src.models.sarcasm_detector import SarcasmDetector
        detector = SarcasmDetector()
        score, cues = detector._check_patterns("Oh great, another Monday")
        assert score > 0
        assert len(cues) > 0

    def test_no_pattern_in_clean_text(self):
        from src.models.sarcasm_detector import SarcasmDetector
        detector = SarcasmDetector()
        score, cues = detector._check_patterns("The weather is nice today")
        assert score == 0
        assert len(cues) == 0

    def test_incongruence_detection(self):
        from src.models.sarcasm_detector import SarcasmDetector
        detector = SarcasmDetector()
        score, cues = detector._check_incongruence(
            "Brilliant, my laptop crashed again"
        )
        assert score > 0  # 'brilliant' + 'crashed' = incongruence

    def test_no_incongruence(self):
        from src.models.sarcasm_detector import SarcasmDetector
        detector = SarcasmDetector()
        score, cues = detector._check_incongruence(
            "I had a nice walk in the park"
        )
        assert score == 0

    def test_feature_signal_lots_of_exclamation(self):
        from src.models.sarcasm_detector import SarcasmDetector
        from src.preprocessing.text_processor import TextFeatures
        detector = SarcasmDetector()
        features = TextFeatures(
            original_text="test",
            cleaned_text="test",
            exclamation_count=5,
            caps_ratio=0.8
        )
        score, cues = detector._check_features(features)
        assert score > 0

    def test_sentiment_adjustment_sarcastic_positive(self):
        from src.models.sarcasm_detector import SarcasmDetector
        detector = SarcasmDetector()
        # Positive text detected as sarcastic should flip to negative
        adjusted = detector._adjust_sentiment(
            base_sentiment=0.9,  # Positive
            sarcasm_score=0.8,
            is_sarcastic=True
        )
        assert adjusted < 0.8 * 2 - 1  # Should be lower than original

    def test_sentiment_adjustment_not_sarcastic(self):
        from src.models.sarcasm_detector import SarcasmDetector
        detector = SarcasmDetector()
        adjusted = detector._adjust_sentiment(
            base_sentiment=0.9,
            sarcasm_score=0.2,
            is_sarcastic=False
        )
        assert adjusted == pytest.approx(0.8, abs=0.01)  # 0.9 * 2 - 1 = 0.8


class TestHelperFunctions:
    """Tests for utility helper functions."""

    def test_sentiment_label_from_score(self):
        from src.utils.helpers import sentiment_label_from_score
        assert sentiment_label_from_score(0.9) == "Very Positive"
        assert sentiment_label_from_score(0.65) == "Positive"
        assert sentiment_label_from_score(0.5) == "Neutral"
        assert sentiment_label_from_score(0.3) == "Negative"
        assert sentiment_label_from_score(0.1) == "Very Negative"

    def test_generate_analysis_id(self):
        from src.utils.helpers import generate_analysis_id
        id1 = generate_analysis_id("test")
        id2 = generate_analysis_id("test")
        assert len(id1) == 16
        assert id1 != id2  # Should be unique (includes timestamp)

    def test_build_sentiment_dna(self):
        from src.utils.helpers import build_sentiment_dna
        scores = {"joy": 0.9, "anger": 0.1, "neutral": 0.5}
        dna = build_sentiment_dna(scores)
        assert len(dna) == 3
        assert dna[0]["emotion"] == "joy"  # Sorted by score
        assert dna[0]["category"] == "positive"
        assert dna[1]["category"] == "neutral"  # neutral = 0.5

    def test_normalize_score(self):
        from src.utils.helpers import normalize_score
        assert normalize_score(5, 0, 10) == 0.5
        assert normalize_score(0, 0, 10) == 0.0
        assert normalize_score(10, 0, 10) == 1.0

    def test_color_for_sentiment(self):
        from src.utils.helpers import color_for_sentiment
        assert color_for_sentiment(0.8).startswith("#")
        assert color_for_sentiment(0.2).startswith("#")
