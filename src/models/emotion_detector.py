"""
SentiScope - Emotion Detection Module
Detects 28 fine-grained emotions using the GoEmotions model.
Goes far beyond positive/negative to identify specific emotional states.
"""

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from loguru import logger
from dataclasses import dataclass, field

from src.utils.helpers import timing_decorator, build_sentiment_dna
from config.settings import get_settings


@dataclass
class EmotionResult:
    """Result from emotion detection."""
    text: str
    primary_emotion: str               # Dominant emotion
    primary_score: float                # Confidence in primary emotion
    top_emotions: list[dict]            # Top N emotions with scores
    emotion_scores: dict[str, float]    # All 28 emotion scores
    emotion_category: str               # positive / negative / neutral / mixed
    sentiment_dna: list[dict]           # DNA Fingerprint data
    emotional_complexity: float         # How many emotions are active (0-1)
    valence: float                      # Overall positive-negative balance


class EmotionDetector:
    """
    28-Emotion Detection using Google's GoEmotions dataset + RoBERTa.
    
    This is a KEY differentiator from basic sentiment systems:
    - Most systems: positive / negative / neutral (3 classes)
    - SentiScope: 28 distinct emotions including admiration, amusement,
      anger, annoyance, approval, caring, confusion, curiosity, desire,
      disappointment, disapproval, disgust, embarrassment, excitement,
      fear, gratitude, grief, joy, love, nervousness, optimism, pride,
      realization, relief, remorse, sadness, surprise, neutral
    
    Also generates a unique "Sentiment DNA Fingerprint" for each text.
    """

    def __init__(self, model_name: str = None):
        settings = get_settings()
        self.model_name = model_name or settings.EMOTION_MODEL
        self.emotion_labels = settings.EMOTION_LABELS
        self.positive_emotions = set(settings.POSITIVE_EMOTIONS)
        self.negative_emotions = set(settings.NEGATIVE_EMOTIONS)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._tokenizer = None
        logger.info(f"EmotionDetector initialized (device: {self.device})")

    def _load_model(self):
        """Lazy-load model."""
        if self._model is None:
            logger.info(f"Loading emotion model: {self.model_name}")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()
            logger.info("Emotion model loaded successfully")

    @timing_decorator
    def detect(self, text: str, top_n: int = 5) -> EmotionResult:
        """
        Detect emotions in text with full 28-emotion granularity.
        
        Args:
            text: Input text
            top_n: Number of top emotions to highlight
            
        Returns:
            EmotionResult with comprehensive emotion analysis
        """
        self._load_model()

        scores = self._predict(text)
        emotion_scores = {
            self.emotion_labels[i]: float(scores[i])
            for i in range(len(self.emotion_labels))
        }

        # Sort by score
        sorted_emotions = sorted(emotion_scores.items(), key=lambda x: -x[1])
        primary_emotion = sorted_emotions[0][0]
        primary_score = sorted_emotions[0][1]

        top_emotions = [
            {"emotion": e, "score": round(s, 4)}
            for e, s in sorted_emotions[:top_n]
        ]

        # Determine overall emotional category
        emotion_category = self._categorize_emotions(emotion_scores)

        # Generate Sentiment DNA Fingerprint
        sentiment_dna = build_sentiment_dna(emotion_scores)

        # Calculate emotional complexity (entropy-based)
        emotional_complexity = self._calculate_complexity(scores)

        # Calculate valence (positive-negative balance)
        valence = self._calculate_valence(emotion_scores)

        return EmotionResult(
            text=text,
            primary_emotion=primary_emotion,
            primary_score=round(primary_score, 4),
            top_emotions=top_emotions,
            emotion_scores={k: round(v, 4) for k, v in emotion_scores.items()},
            emotion_category=emotion_category,
            sentiment_dna=sentiment_dna,
            emotional_complexity=round(emotional_complexity, 4),
            valence=round(valence, 4)
        )

    def _predict(self, text: str) -> np.ndarray:
        """Run emotion model inference."""
        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self._model(**inputs)
            # GoEmotions uses sigmoid (multi-label) not softmax
            probabilities = torch.sigmoid(outputs.logits)

        return probabilities.cpu().numpy()[0]

    def _categorize_emotions(self, emotion_scores: dict[str, float]) -> str:
        """Determine if the overall emotional tone is positive, negative, neutral, or mixed."""
        pos_total = sum(emotion_scores.get(e, 0) for e in self.positive_emotions)
        neg_total = sum(emotion_scores.get(e, 0) for e in self.negative_emotions)

        # Check for mixed emotions
        pos_active = sum(1 for e in self.positive_emotions if emotion_scores.get(e, 0) > 0.3)
        neg_active = sum(1 for e in self.negative_emotions if emotion_scores.get(e, 0) > 0.3)

        if pos_active >= 2 and neg_active >= 2:
            return "mixed"
        elif pos_total > neg_total * 1.5:
            return "positive"
        elif neg_total > pos_total * 1.5:
            return "negative"
        elif abs(pos_total - neg_total) < 0.1:
            return "neutral"
        else:
            return "mixed"

    def _calculate_complexity(self, scores: np.ndarray) -> float:
        """
        Calculate emotional complexity using normalized entropy.
        High complexity = many emotions active (text evokes mixed feelings)
        Low complexity = one dominant emotion
        """
        # Normalize scores to form a probability distribution
        total = np.sum(scores)
        if total == 0:
            return 0.0

        probs = scores / total
        # Remove zeros to avoid log(0)
        probs = probs[probs > 0]
        # Shannon entropy, normalized by max entropy
        entropy = -np.sum(probs * np.log2(probs))
        max_entropy = np.log2(len(scores))

        return float(entropy / max_entropy) if max_entropy > 0 else 0.0

    def _calculate_valence(self, emotion_scores: dict[str, float]) -> float:
        """
        Calculate emotional valence: -1 (very negative) to +1 (very positive).
        Provides a single-axis summary of the emotional state.
        """
        pos_sum = sum(emotion_scores.get(e, 0) for e in self.positive_emotions)
        neg_sum = sum(emotion_scores.get(e, 0) for e in self.negative_emotions)
        total = pos_sum + neg_sum

        if total == 0:
            return 0.0

        return float((pos_sum - neg_sum) / total)

    def detect_batch(self, texts: list[str], top_n: int = 5) -> list[EmotionResult]:
        """Batch emotion detection."""
        return [self.detect(text, top_n) for text in texts]
