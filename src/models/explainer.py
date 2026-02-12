"""
SentiScope - Explainable AI (XAI) Module
Shows WHY the model made its prediction using word-level contribution analysis.

Instead of a black-box "this is positive", SentiScope shows:
- Which specific words pushed the sentiment positive or negative
- A word-level heatmap of sentiment contributions
- Counterfactual analysis: "removing word X would change the score by Y"

This is extremely impressive in interviews because it demonstrates
understanding of model interpretability - a hot topic in ML.
"""

import re
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from loguru import logger
from dataclasses import dataclass, field

from src.utils.helpers import timing_decorator


@dataclass
class WordContribution:
    """Contribution of a single word to the overall sentiment."""
    word: str
    position: int
    contribution: float         # Positive = pushes positive, Negative = pushes negative
    importance: float           # Absolute importance (0-1)
    direction: str              # "positive", "negative", or "neutral"


@dataclass
class ExplainabilityResult:
    """Full explainability analysis result."""
    text: str
    word_contributions: list[WordContribution]
    top_positive_words: list[dict]     # Words most pushing positive
    top_negative_words: list[dict]     # Words most pushing negative
    heatmap_data: list[dict]           # For visualization
    counterfactuals: list[dict]        # "If you remove X, score changes by Y"
    base_score: float
    explanation_summary: str


class SentimentExplainer:
    """
    Explainable Sentiment Analysis using input perturbation (occlusion).
    
    Technique: Systematically mask each word and measure how the 
    prediction changes. Words that cause the biggest change when
    removed are the most important for the prediction.
    
    This is similar to LIME/SHAP but optimized for real-time analysis
    and specifically designed for sentiment interpretation.
    
    Interview talking points:
    - "We use occlusion-based attribution to explain predictions"
    - "Each word gets an importance score showing its contribution"
    - "The system can generate counterfactual explanations"
    """

    def __init__(self, model_name: str = "nlptown/bert-base-multilingual-uncased-sentiment"):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._tokenizer = None
        logger.info("SentimentExplainer initialized")

    def _load_model(self):
        """Lazy-load model."""
        if self._model is None:
            logger.info(f"Loading explainability model: {self.model_name}")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()

    def _predict_score(self, text: str) -> float:
        """Get a single sentiment score for text."""
        inputs = self._tokenizer(
            text, return_tensors="pt", truncation=True,
            max_length=512, padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self._model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1).cpu().numpy()[0]

        weights = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        return float(np.sum(probs * weights))

    @timing_decorator
    def explain(self, text: str, top_n: int = 5) -> ExplainabilityResult:
        """
        Generate word-level explanations for sentiment prediction.
        
        Uses occlusion-based attribution: remove each word one at a time
        and measure how the sentiment score changes.
        
        Args:
            text: Input text to explain
            top_n: Number of top positive/negative words to highlight
            
        Returns:
            ExplainabilityResult with comprehensive interpretability data
        """
        self._load_model()

        # Get base prediction
        base_score = self._predict_score(text)

        # Tokenize into words (preserve positions)
        words = text.split()
        if not words:
            return self._empty_result(text, base_score)

        # Compute contribution of each word via occlusion
        contributions = []
        for i, word in enumerate(words):
            # Create text with word removed
            masked_words = words[:i] + words[i+1:]
            if not masked_words:
                continue
            masked_text = ' '.join(masked_words)

            # Score without this word
            masked_score = self._predict_score(masked_text)

            # Contribution = how much removing this word changes the score
            # Positive contribution means word pushes sentiment up (positive)
            contribution = base_score - masked_score
            importance = abs(contribution)

            if contribution > 0.02:
                direction = "positive"
            elif contribution < -0.02:
                direction = "negative"
            else:
                direction = "neutral"

            contributions.append(WordContribution(
                word=word,
                position=i,
                contribution=round(contribution, 4),
                importance=round(importance, 4),
                direction=direction
            ))

        # Sort by importance
        contributions.sort(key=lambda x: x.importance, reverse=True)

        # Top positive and negative words
        top_positive = [
            {"word": c.word, "contribution": c.contribution, "position": c.position}
            for c in contributions if c.direction == "positive"
        ][:top_n]

        top_negative = [
            {"word": c.word, "contribution": c.contribution, "position": c.position}
            for c in contributions if c.direction == "negative"
        ][:top_n]

        # Heatmap data (for visualization)
        # Normalize contributions for color mapping
        max_contrib = max(c.importance for c in contributions) if contributions else 1
        heatmap_data = []
        for c in sorted(contributions, key=lambda x: x.position):
            normalized = c.contribution / max_contrib if max_contrib > 0 else 0
            heatmap_data.append({
                "word": c.word,
                "position": c.position,
                "value": round(normalized, 4),
                "raw_contribution": c.contribution,
                "color": self._contribution_to_color(normalized)
            })

        # Generate counterfactuals
        counterfactuals = self._generate_counterfactuals(
            words, base_score, contributions[:5]
        )

        # Summary explanation
        explanation_summary = self._generate_summary(
            base_score, top_positive, top_negative
        )

        return ExplainabilityResult(
            text=text,
            word_contributions=contributions,
            top_positive_words=top_positive,
            top_negative_words=top_negative,
            heatmap_data=heatmap_data,
            counterfactuals=counterfactuals,
            base_score=round(base_score, 4),
            explanation_summary=explanation_summary
        )

    def _generate_counterfactuals(self, words: list[str], base_score: float,
                                    top_contributions: list[WordContribution]) -> list[dict]:
        """
        Generate counterfactual explanations.
        "If the word 'terrible' was removed, the sentiment would change from 0.2 to 0.65"
        """
        counterfactuals = []
        for contrib in top_contributions:
            if contrib.importance < 0.03:
                continue

            new_words = words[:contrib.position] + words[contrib.position + 1:]
            new_score = self._predict_score(' '.join(new_words)) if new_words else 0.5

            counterfactuals.append({
                "word_removed": contrib.word,
                "original_score": round(base_score, 4),
                "new_score": round(new_score, 4),
                "score_change": round(new_score - base_score, 4),
                "explanation": (
                    f"Removing '{contrib.word}' would change the sentiment "
                    f"from {base_score:.2f} to {new_score:.2f} "
                    f"({'more positive' if new_score > base_score else 'more negative'})"
                )
            })

        return counterfactuals

    def _contribution_to_color(self, normalized_value: float) -> str:
        """Convert contribution value to a hex color for heatmap."""
        if normalized_value > 0.1:
            # Positive contribution → green shades
            intensity = min(int(abs(normalized_value) * 200 + 55), 255)
            return f"#{255 - intensity:02x}{intensity:02x}50"
        elif normalized_value < -0.1:
            # Negative contribution → red shades
            intensity = min(int(abs(normalized_value) * 200 + 55), 255)
            return f"#{intensity:02x}{255 - intensity:02x}50"
        else:
            return "#E0E0E0"  # Neutral gray

    def _generate_summary(self, base_score: float, top_positive: list,
                           top_negative: list) -> str:
        """Generate a human-readable explanation summary."""
        parts = []

        if base_score >= 0.6:
            parts.append(f"The text has a positive sentiment (score: {base_score:.2f}).")
        elif base_score <= 0.4:
            parts.append(f"The text has a negative sentiment (score: {base_score:.2f}).")
        else:
            parts.append(f"The text has a neutral/mixed sentiment (score: {base_score:.2f}).")

        if top_positive:
            pos_words = ", ".join(f"'{w['word']}'" for w in top_positive[:3])
            parts.append(f"Key positive drivers: {pos_words}.")

        if top_negative:
            neg_words = ", ".join(f"'{w['word']}'" for w in top_negative[:3])
            parts.append(f"Key negative drivers: {neg_words}.")

        return " ".join(parts)

    def _empty_result(self, text: str, base_score: float) -> ExplainabilityResult:
        """Return empty result for empty/very short text."""
        return ExplainabilityResult(
            text=text,
            word_contributions=[],
            top_positive_words=[],
            top_negative_words=[],
            heatmap_data=[],
            counterfactuals=[],
            base_score=round(base_score, 4),
            explanation_summary="Text too short for detailed explanation."
        )
