"""
SentiScope - Sarcasm Detection Module
Identifies sarcastic statements that would fool basic sentiment analyzers.

This is a CRITICAL differentiator - most sentiment systems classify
"Oh great, another Monday" as positive. SentiScope catches the sarcasm.
"""

import torch
import numpy as np
import re
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from loguru import logger
from dataclasses import dataclass, field

from src.utils.helpers import timing_decorator
from src.preprocessing.text_processor import TextFeatures


@dataclass
class SarcasmResult:
    """Result from sarcasm detection."""
    text: str
    is_sarcastic: bool              # Binary sarcasm flag
    sarcasm_score: float            # 0-1 probability of sarcasm
    confidence: float               # Model confidence
    linguistic_cues: list[str]      # What cues suggest sarcasm
    adjusted_sentiment: float       # Sentiment AFTER sarcasm adjustment (-1 to 1)
    explanation: str                # Human-readable explanation


class SarcasmDetector:
    """
    Multi-signal sarcasm detection combining:
    1. Transformer-based classification
    2. Linguistic pattern matching (punctuation, capitalization, contrast)
    3. Sentiment-context incongruence detection
    
    Why this matters:
    - "Oh wonderful, my flight is delayed 5 hours" → Basic systems say POSITIVE
    - SentiScope detects sarcasm → correctly identifies NEGATIVE sentiment
    """

    # Common sarcastic patterns
    SARCASM_PATTERNS = [
        r'\boh\s+great\b',
        r'\boh\s+wonderful\b',
        r'\boh\s+joy\b',
        r'\boh\s+fantastic\b',
        r'\byeah\s+right\b',
        r'\bsure\b.*\btotally\b',
        r'\bwhat\s+a\s+surprise\b',
        r'\bhow\s+lovely\b',
        r'\bthanks\s+a\s+lot\b(?!.*genuinely)',
        r'\bjust\s+what\s+I\s+(?:needed|wanted)\b',
        r'\bclearly\b.*\bgenius\b',
        r'\bno\s+kidding\b',
        r'\bwho\s+would\s+have\s+(?:thought|guessed)\b',
        r'\bshocking\b',
        r'\bwow\b.*\b(?:just|really)\b',
    ]

    # Words that are positive but often used sarcastically
    SARCASM_PRONE_WORDS = {
        'brilliant', 'genius', 'wonderful', 'fantastic', 'amazing',
        'great', 'perfect', 'lovely', 'excellent', 'outstanding',
        'spectacular', 'magnificent', 'terrific', 'superb', 'marvelous'
    }

    # Negative context words that signal sarcasm when paired with positive words
    NEGATIVE_CONTEXT = {
        'delay', 'delayed', 'broke', 'broken', 'fail', 'failed', 'crash',
        'crashed', 'error', 'bug', 'wait', 'waiting', 'lost', 'lose',
        'stuck', 'waste', 'terrible', 'horrible', 'awful', 'worst',
        'ruined', 'disaster', 'nightmare', 'pathetic', 'useless'
    }

    def __init__(self, model_name: str = "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis"):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._tokenizer = None
        self.sarcasm_patterns_compiled = [re.compile(p, re.IGNORECASE) for p in self.SARCASM_PATTERNS]
        logger.info(f"SarcasmDetector initialized (device: {self.device})")

    def _load_model(self):
        """Lazy-load model."""
        if self._model is None:
            logger.info(f"Loading sarcasm-assist model: {self.model_name}")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()
            logger.info("Sarcasm-assist model loaded successfully")

    @timing_decorator
    def detect(self, text: str, text_features: TextFeatures = None,
               base_sentiment_score: float = None) -> SarcasmResult:
        """
        Detect sarcasm using multi-signal approach.
        
        Args:
            text: Input text
            text_features: Pre-extracted text features (optional)
            base_sentiment_score: Sentiment score from the main analyzer (0-1)
        
        Returns:
            SarcasmResult with sarcasm analysis and adjusted sentiment
        """
        self._load_model()
        linguistic_cues = []

        # Signal 1: Linguistic pattern matching
        pattern_score, pattern_cues = self._check_patterns(text)
        linguistic_cues.extend(pattern_cues)

        # Signal 2: Positive-negative incongruence
        incongruence_score, incong_cues = self._check_incongruence(text)
        linguistic_cues.extend(incong_cues)

        # Signal 3: Text feature signals (caps, elongation, punctuation)
        feature_score = 0.0
        if text_features:
            feature_score, feat_cues = self._check_features(text_features)
            linguistic_cues.extend(feat_cues)

        # Signal 4: Model-based detection (use sentiment model as a proxy)
        model_score = self._model_predict(text)

        # Combine signals with weighted voting
        weights = {
            'pattern': 0.30,
            'incongruence': 0.30,
            'features': 0.15,
            'model': 0.25
        }

        combined_score = (
            weights['pattern'] * pattern_score +
            weights['incongruence'] * incongruence_score +
            weights['features'] * feature_score +
            weights['model'] * model_score
        )

        is_sarcastic = combined_score > 0.45
        confidence = abs(combined_score - 0.5) * 2  # Distance from decision boundary

        # Adjust sentiment if sarcasm detected
        adjusted_sentiment = self._adjust_sentiment(
            base_sentiment_score, combined_score, is_sarcastic
        )

        # Generate explanation
        explanation = self._generate_explanation(
            is_sarcastic, combined_score, linguistic_cues
        )

        return SarcasmResult(
            text=text,
            is_sarcastic=is_sarcastic,
            sarcasm_score=round(combined_score, 4),
            confidence=round(confidence, 4),
            linguistic_cues=linguistic_cues,
            adjusted_sentiment=round(adjusted_sentiment, 4),
            explanation=explanation
        )

    def _check_patterns(self, text: str) -> tuple[float, list[str]]:
        """Check for known sarcastic linguistic patterns."""
        matches = []
        for pattern in self.sarcasm_patterns_compiled:
            if pattern.search(text):
                matches.append(f"Sarcastic pattern: '{pattern.pattern}'")

        score = min(len(matches) * 0.4, 1.0) if matches else 0.0
        return score, matches

    def _check_incongruence(self, text: str) -> tuple[float, list[str]]:
        """
        Detect positive-word + negative-context incongruence.
        E.g., "Brilliant, my laptop crashed again" has positive 'brilliant'
        with negative context 'crashed'.
        """
        text_lower = text.lower()
        words = set(re.findall(r'\b\w+\b', text_lower))

        positive_found = words & self.SARCASM_PRONE_WORDS
        negative_found = words & self.NEGATIVE_CONTEXT

        cues = []
        if positive_found and negative_found:
            cues.append(
                f"Incongruence: positive words {positive_found} "
                f"with negative context {negative_found}"
            )
            score = min(0.3 + 0.2 * len(positive_found) + 0.2 * len(negative_found), 1.0)
        else:
            score = 0.0

        return score, cues

    def _check_features(self, features: TextFeatures) -> tuple[float, list[str]]:
        """Use extracted text features to detect sarcasm signals."""
        cues = []
        score = 0.0

        # Excessive punctuation (e.g., "Great!!!" or "Really???")
        if features.exclamation_count > 2:
            cues.append(f"Excessive exclamation marks ({features.exclamation_count})")
            score += 0.2

        # All caps ratio
        if features.caps_ratio > 0.6:
            cues.append(f"High capitalization ratio ({features.caps_ratio:.0%})")
            score += 0.25

        # Elongated words ("sooooo good" can be sarcastic)
        if features.elongated_words:
            cues.append(f"Elongated words detected")
            score += 0.15

        # Questions following statements (rhetorical = sarcastic?)
        if features.question_count > 0 and features.exclamation_count > 0:
            cues.append("Mixed punctuation (questions + exclamations)")
            score += 0.15

        return min(score, 1.0), cues

    def _model_predict(self, text: str) -> float:
        """
        Use the sentiment model as a sarcasm proxy.
        If the model is very confident about positive sentiment but
        linguistic cues suggest otherwise, that's a sarcasm signal.
        """
        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self._model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)

        probs = probs.cpu().numpy()[0]
        # High confidence in any single class could indicate unusual text
        max_prob = float(np.max(probs))
        entropy = -np.sum(probs * np.log2(probs + 1e-8))

        # Low entropy + positive prediction is suspicious for sarcasm
        return max(0, 1 - entropy) * 0.5

    def _adjust_sentiment(self, base_sentiment: float, sarcasm_score: float,
                           is_sarcastic: bool) -> float:
        """
        Adjust sentiment score based on sarcasm detection.
        If sarcasm is detected in positive text, flip toward negative.
        """
        if base_sentiment is None:
            base_sentiment = 0.5

        if not is_sarcastic:
            return base_sentiment * 2 - 1  # Convert 0-1 to -1 to 1

        # Flip sentiment proportionally to sarcasm confidence
        adjusted = base_sentiment * 2 - 1  # Convert to -1 to 1
        flip_strength = sarcasm_score * 0.8  # Don't fully flip

        if adjusted > 0:
            # Positive text detected as sarcastic → flip toward negative
            adjusted = adjusted * (1 - flip_strength) - flip_strength * abs(adjusted)
        # If already negative and sarcastic, it might be double-negative (genuine positive)
        else:
            adjusted = adjusted * (1 - flip_strength * 0.5)

        return max(-1.0, min(1.0, adjusted))

    def _generate_explanation(self, is_sarcastic: bool, score: float,
                               cues: list[str]) -> str:
        """Generate human-readable explanation of the sarcasm analysis."""
        if not is_sarcastic:
            return "No significant sarcasm indicators detected. Text appears to be genuine."

        cue_text = "; ".join(cues[:3]) if cues else "subtle contextual signals"
        confidence_word = "likely" if score > 0.7 else "possibly"

        return (
            f"Text is {confidence_word} sarcastic (score: {score:.2f}). "
            f"Detected signals: {cue_text}. "
            f"The expressed sentiment may be opposite to its literal meaning."
        )
