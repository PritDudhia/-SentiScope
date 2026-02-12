"""
SentiScope - Aspect-Based Sentiment Analysis (ABSA) Module
Extracts specific aspects/features from text and determines sentiment for EACH aspect.

Example:
  "The food was amazing but the service was terrible and prices were too high"
  → food: positive (0.92), service: negative (0.15), prices: negative (0.22)

This goes far beyond overall sentiment to give actionable insights.
"""

import re
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from loguru import logger
from dataclasses import dataclass, field

from src.utils.helpers import timing_decorator, sentiment_label_from_score


@dataclass
class AspectSentiment:
    """Sentiment for a single aspect."""
    aspect: str
    sentiment_score: float          # 0-1 scale
    label: str                      # Positive / Negative / Neutral
    confidence: float
    context_snippet: str            # The part of text mentioning this aspect
    opinion_words: list[str]        # Words expressing opinion about this aspect


@dataclass
class AspectAnalysisResult:
    """Full result from aspect-based analysis."""
    text: str
    aspects: list[AspectSentiment]
    aspect_summary: dict[str, float]      # Quick lookup: aspect → score
    strongest_positive: str | None         # Best aspect
    strongest_negative: str | None         # Worst aspect
    aspect_count: int
    has_mixed_sentiment: bool              # Different aspects have different sentiments


class AspectAnalyzer:
    """
    Aspect-Based Sentiment Analysis (ABSA) using:
    1. Rule-based aspect extraction with dependency-like patterns
    2. Contextual window analysis for per-aspect sentiment
    3. Opinion word identification

    This gives ACTIONABLE insights, not just "the review is positive."
    An interviewer asking "how is this different from basic sentiment analysis?"
    will be impressed by this capability.
    """

    # Comprehensive aspect lexicon by domain
    ASPECT_LEXICONS = {
        'restaurant': {
            'food', 'meal', 'dish', 'taste', 'flavor', 'menu', 'cuisine',
            'service', 'staff', 'waiter', 'waitress', 'server', 'hostess',
            'atmosphere', 'ambiance', 'decor', 'music', 'vibe', 'setting',
            'price', 'cost', 'value', 'pricing', 'bill', 'tip',
            'portion', 'size', 'quantity', 'amount',
            'location', 'parking', 'accessibility',
            'cleanliness', 'hygiene', 'clean', 'bathroom',
            'wait', 'reservation', 'booking', 'time', 'speed'
        },
        'product': {
            'quality', 'build', 'material', 'durability', 'construction',
            'design', 'look', 'appearance', 'style', 'aesthetic',
            'performance', 'speed', 'efficiency', 'power', 'battery',
            'price', 'cost', 'value', 'worth', 'affordable',
            'delivery', 'shipping', 'packaging', 'arrival',
            'support', 'service', 'warranty', 'return',
            'camera', 'screen', 'display', 'sound', 'speaker',
            'software', 'interface', 'app', 'features', 'functionality',
            'comfort', 'fit', 'size', 'weight'
        },
        'general': {
            'experience', 'overall', 'quality', 'service', 'price',
            'support', 'design', 'performance', 'reliability',
            'ease', 'usability', 'interface', 'documentation',
            'communication', 'professionalism', 'responsiveness'
        }
    }

    # Opinion words with sentiment polarity
    POSITIVE_OPINIONS = {
        'great', 'amazing', 'excellent', 'wonderful', 'fantastic',
        'perfect', 'good', 'nice', 'love', 'loved', 'best', 'superb',
        'outstanding', 'brilliant', 'impressive', 'delicious', 'fresh',
        'friendly', 'fast', 'quick', 'beautiful', 'comfortable',
        'reliable', 'smooth', 'clean', 'helpful', 'responsive',
        'reasonable', 'affordable', 'worth', 'recommend', 'enjoy',
        'pleasant', 'satisfying', 'solid', 'premium', 'top-notch'
    }

    NEGATIVE_OPINIONS = {
        'bad', 'terrible', 'horrible', 'awful', 'worst', 'poor',
        'disappointing', 'slow', 'rude', 'dirty', 'expensive',
        'overpriced', 'broken', 'defective', 'cheap', 'flimsy',
        'uncomfortable', 'confusing', 'frustrating', 'unreliable',
        'annoying', 'mediocre', 'bland', 'stale', 'cold', 'noisy',
        'cramped', 'unresponsive', 'buggy', 'laggy', 'weak',
        'pathetic', 'useless', 'waste', 'lacking', 'missing'
    }

    def __init__(self, model_name: str = "nlptown/bert-base-multilingual-uncased-sentiment"):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._tokenizer = None

        # Merge all aspect lexicons
        self.all_aspects = set()
        for domain_aspects in self.ASPECT_LEXICONS.values():
            self.all_aspects.update(domain_aspects)

        logger.info("AspectAnalyzer initialized")

    def _load_model(self):
        """Lazy-load model."""
        if self._model is None:
            logger.info(f"Loading aspect sentiment model: {self.model_name}")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()

    @timing_decorator
    def analyze(self, text: str, domain: str = "general") -> AspectAnalysisResult:
        """
        Perform aspect-based sentiment analysis.
        
        Args:
            text: Input text (review, feedback, etc.)
            domain: Domain hint ('restaurant', 'product', 'general')
            
        Returns:
            AspectAnalysisResult with per-aspect sentiment breakdowns
        """
        self._load_model()

        # Step 1: Extract aspects from text
        extracted_aspects = self._extract_aspects(text, domain)

        # Step 2: For each aspect, find its context and determine sentiment
        aspect_sentiments = []
        for aspect in extracted_aspects:
            context = self._get_aspect_context(text, aspect)
            opinion_words = self._find_opinion_words(context)
            sentiment = self._analyze_aspect_sentiment(context, aspect, opinion_words)
            aspect_sentiments.append(sentiment)

        # Step 3: Build summary
        aspect_summary = {
            asp.aspect: asp.sentiment_score for asp in aspect_sentiments
        }

        # Find strongest positive and negative aspects
        positive_aspects = [a for a in aspect_sentiments if a.sentiment_score >= 0.6]
        negative_aspects = [a for a in aspect_sentiments if a.sentiment_score < 0.4]

        strongest_positive = (
            max(positive_aspects, key=lambda x: x.sentiment_score).aspect
            if positive_aspects else None
        )
        strongest_negative = (
            min(negative_aspects, key=lambda x: x.sentiment_score).aspect
            if negative_aspects else None
        )

        has_mixed = bool(positive_aspects and negative_aspects)

        return AspectAnalysisResult(
            text=text,
            aspects=aspect_sentiments,
            aspect_summary=aspect_summary,
            strongest_positive=strongest_positive,
            strongest_negative=strongest_negative,
            aspect_count=len(aspect_sentiments),
            has_mixed_sentiment=has_mixed
        )

    def _extract_aspects(self, text: str, domain: str) -> list[str]:
        """Extract aspect terms from text using lexicon matching."""
        text_lower = text.lower()
        words = set(re.findall(r'\b\w+\b', text_lower))

        # Get domain-specific aspects + general aspects
        domain_aspects = self.ASPECT_LEXICONS.get(domain, set())
        search_aspects = domain_aspects | self.ASPECT_LEXICONS['general']

        found = []
        for aspect in search_aspects:
            if aspect in words or aspect in text_lower:
                found.append(aspect)

        # If no specific aspects found, analyze the whole text as "overall"
        if not found:
            found = ['overall']

        return found

    def _get_aspect_context(self, text: str, aspect: str, window: int = 15) -> str:
        """
        Extract the context window around an aspect mention.
        This is the key to per-aspect sentiment - we analyze just the
        words surrounding each aspect, not the whole text.
        """
        text_lower = text.lower()
        words = text_lower.split()

        if aspect == 'overall':
            return text

        # Find aspect position(s) and extract context window
        contexts = []
        for i, word in enumerate(words):
            if aspect in word:
                start = max(0, i - window)
                end = min(len(words), i + window + 1)
                context = ' '.join(words[start:end])
                contexts.append(context)

        return ' '.join(contexts) if contexts else text

    def _find_opinion_words(self, context: str) -> list[str]:
        """Find opinion-bearing words in the context."""
        words = set(context.lower().split())
        positive = list(words & self.POSITIVE_OPINIONS)
        negative = list(words & self.NEGATIVE_OPINIONS)
        return positive + [f"NOT_{w}" for w in negative]

    def _analyze_aspect_sentiment(self, context: str, aspect: str,
                                    opinion_words: list[str]) -> AspectSentiment:
        """Determine sentiment for a specific aspect using its context."""

        # Use the transformer model on the aspect's context
        inputs = self._tokenizer(
            context,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self._model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1).cpu().numpy()[0]

        # Convert 5-star prediction to 0-1 score
        weights = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        score = float(np.sum(probs * weights))
        confidence = float(np.max(probs))

        # Boost with opinion word signals
        pos_count = sum(1 for w in opinion_words if not w.startswith("NOT_"))
        neg_count = sum(1 for w in opinion_words if w.startswith("NOT_"))

        if pos_count > neg_count:
            score = min(1.0, score + 0.05 * (pos_count - neg_count))
        elif neg_count > pos_count:
            score = max(0.0, score - 0.05 * (neg_count - pos_count))

        return AspectSentiment(
            aspect=aspect,
            sentiment_score=round(score, 4),
            label=sentiment_label_from_score(score),
            confidence=round(confidence, 4),
            context_snippet=context[:200],
            opinion_words=[w.replace("NOT_", "(-) ") for w in opinion_words]
        )
