"""
SentiScope - Core Sentiment Analyzer
Multi-model sentiment analysis with confidence scoring and sentence-level breakdown.
Uses a fine-tuned BERT model for nuanced 5-star sentiment classification.
"""

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from loguru import logger
from dataclasses import dataclass

from src.utils.helpers import timing_decorator, normalize_score, sentiment_label_from_score


@dataclass
class SentimentResult:
    """Result from sentiment analysis."""
    text: str
    overall_score: float          # 0-1 scale (0=very negative, 1=very positive)
    label: str                    # Human-readable label
    confidence: float             # Model confidence in prediction
    star_rating: int              # 1-5 star rating
    scores_by_star: dict          # Score for each star rating (1-5)
    sentence_sentiments: list     # Per-sentence breakdown
    sentiment_flow: list[float]   # How sentiment changes across sentences


class SentimentAnalyzer:
    """
    Advanced sentiment analyzer using transformer-based models.
    
    Features:
    - 5-star granular sentiment (not just pos/neg)
    - Sentence-level sentiment breakdown  
    - Sentiment flow tracking (how sentiment shifts through text)
    - Confidence-aware predictions
    """

    def __init__(self, model_name: str = "nlptown/bert-base-multilingual-uncased-sentiment"):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._tokenizer = None
        logger.info(f"SentimentAnalyzer initialized (device: {self.device})")

    def _load_model(self):
        """Lazy-load model on first use to speed up startup."""
        if self._model is None:
            logger.info(f"Loading sentiment model: {self.model_name}")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()
            logger.info("Sentiment model loaded successfully")

    # Contrast conjunctions — the clause AFTER these typically carries the speaker's real intent
    CONTRAST_WORDS = {'but', 'however', 'although', 'though', 'yet', 'nevertheless', 'except', 'unfortunately'}

    @timing_decorator
    def analyze(self, text: str, sentences: list[str] = None,
                text_features=None) -> SentimentResult:
        """
        Perform comprehensive sentiment analysis on text.
        
        Args:
            text: Input text to analyze
            sentences: Pre-split sentences (optional, will auto-split if not provided)
            text_features: Pre-extracted TextFeatures for contrast-aware scoring
        
        Returns:
            SentimentResult with overall and sentence-level analysis
        """
        self._load_model()

        # Overall sentiment (raw model score)
        overall_scores = self._predict(text)
        raw_score = self._stars_to_score(overall_scores)
        confidence = float(np.max(overall_scores))

        # Contrast-aware adjustment:
        # "very boring day BUT I learnt a lot" → the post-"but" clause is the real message
        overall_score = self._contrast_aware_score(text, raw_score, text_features)

        # Recalculate star rating from adjusted score
        star_rating = max(1, min(5, round(overall_score * 4) + 1))

        # Sentence-level and clause-level analysis
        sentence_sentiments = []
        sentiment_flow = []

        if sentences is None:
            import re
            sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]

        # Also split on contrast words for clause-level granularity
        clauses = self._split_into_clauses(text)
        analysis_units = clauses if len(clauses) > len(sentences) else sentences

        for unit in analysis_units:
            if len(unit.split()) < 2:  # Skip very short fragments
                continue
            unit_scores = self._predict(unit)
            unit_score = self._stars_to_score(unit_scores)
            sentiment_flow.append(unit_score)
            sentence_sentiments.append({
                "sentence": unit,
                "score": round(unit_score, 4),
                "label": sentiment_label_from_score(unit_score),
                "confidence": round(float(np.max(unit_scores)), 4)
            })

        return SentimentResult(
            text=text,
            overall_score=round(overall_score, 4),
            label=sentiment_label_from_score(overall_score),
            confidence=round(confidence, 4),
            star_rating=star_rating,
            scores_by_star={
                f"{i+1}_star": round(float(overall_scores[i]), 4)
                for i in range(len(overall_scores))
            },
            sentence_sentiments=sentence_sentiments,
            sentiment_flow=sentiment_flow
        )

    def _split_into_clauses(self, text: str) -> list[str]:
        """Split text into clauses on contrast words (but, however, yet...) AND punctuation."""
        import re
        # Split on contrast words (keep the word with the second clause for context)
        pattern = r'\s+(?=' + '|'.join(self.CONTRAST_WORDS) + r')\b'
        parts = re.split(pattern, text, flags=re.IGNORECASE)
        # Also split each part on sentence boundaries
        clauses = []
        for part in parts:
            sub = [s.strip() for s in re.split(r'(?<=[.!?])\s+', part) if s.strip()]
            clauses.extend(sub if sub else [part.strip()])
        return [c for c in clauses if c]

    def _contrast_aware_score(self, text: str, raw_score: float,
                               text_features=None) -> float:
        """
        Adjust sentiment when contrast conjunctions are detected.
        
        In English, the clause AFTER 'but/however/yet' typically carries the
        speaker's real intent:
          "boring day BUT I learnt a lot"  → real message is positive
          "great food BUT terrible service" → real message is negative
        
        We score each clause independently and weight the post-contrast clause
        at 60% vs 40% for the pre-contrast clause.
        """
        # Quick check: does the text contain a contrast word?
        text_lower = text.lower()
        found_contrast = None
        for cw in self.CONTRAST_WORDS:
            # Match whole word only
            import re
            if re.search(r'\b' + cw + r'\b', text_lower):
                found_contrast = cw
                break

        if not found_contrast:
            return raw_score

        # Split at the contrast word
        import re
        parts = re.split(r'\b' + found_contrast + r'\b', text, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            return raw_score

        pre_clause = parts[0].strip()
        post_clause = parts[1].strip()

        pre_score = self._stars_to_score(self._predict(pre_clause))
        post_score = self._stars_to_score(self._predict(post_clause))

        # Weight: post-contrast clause gets 60% weight (it's the real message)
        PRE_WEIGHT = 0.40
        POST_WEIGHT = 0.60
        adjusted = pre_score * PRE_WEIGHT + post_score * POST_WEIGHT

        logger.debug(
            f"Contrast-aware adjustment: pre='{pre_clause}'({pre_score:.2f}) "
            f"{found_contrast} post='{post_clause}'({post_score:.2f}) → {adjusted:.2f}"
        )

        return adjusted

    def _predict(self, text: str) -> np.ndarray:
        """Run model inference on a single text."""
        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self._model(**inputs)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)

        return probabilities.cpu().numpy()[0]

    def _stars_to_score(self, star_probs: np.ndarray) -> float:
        """Convert 5-star probability distribution to 0-1 score."""
        # Weighted average: 1-star=0.0, 2-star=0.25, 3-star=0.5, 4-star=0.75, 5-star=1.0
        weights = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        return float(np.sum(star_probs * weights))

    @timing_decorator
    def analyze_batch(self, texts: list[str]) -> list[SentimentResult]:
        """Analyze multiple texts efficiently."""
        return [self.analyze(text) for text in texts]

    def get_sentiment_shift_points(self, sentiment_flow: list[float], threshold: float = 0.2) -> list[dict]:
        """
        Detect significant sentiment shifts in the flow.
        Useful for identifying turning points in reviews/documents.
        """
        shifts = []
        for i in range(1, len(sentiment_flow)):
            delta = sentiment_flow[i] - sentiment_flow[i-1]
            if abs(delta) >= threshold:
                shifts.append({
                    "position": i,
                    "from_score": round(sentiment_flow[i-1], 4),
                    "to_score": round(sentiment_flow[i], 4),
                    "delta": round(delta, 4),
                    "direction": "positive_shift" if delta > 0 else "negative_shift"
                })
        return shifts
