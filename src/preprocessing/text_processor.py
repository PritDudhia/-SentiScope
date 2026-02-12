"""
SentiScope - Advanced Text Preprocessing Pipeline
Handles text cleaning, normalization, and feature extraction for sentiment analysis.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from loguru import logger


@dataclass
class TextFeatures:
    """Extracted meta-features from text that influence sentiment interpretation."""
    original_text: str
    cleaned_text: str
    word_count: int = 0
    sentence_count: int = 0
    exclamation_count: int = 0
    question_count: int = 0
    caps_ratio: float = 0.0
    elongated_words: list[str] = field(default_factory=list)
    emoticons: list[str] = field(default_factory=list)
    negation_count: int = 0
    contrast_signals: list[str] = field(default_factory=list)
    intensity_modifiers: list[str] = field(default_factory=list)

    @property
    def has_strong_punctuation(self) -> bool:
        return self.exclamation_count > 1 or self.caps_ratio > 0.5

    @property
    def has_contrast(self) -> bool:
        return len(self.contrast_signals) > 0

    @property
    def emotional_intensity(self) -> float:
        """Score 0-1 indicating how emotionally intense the text is."""
        score = 0.0
        score += min(self.exclamation_count * 0.15, 0.3)
        score += min(self.caps_ratio * 0.5, 0.25)
        score += min(len(self.elongated_words) * 0.1, 0.2)
        score += min(len(self.emoticons) * 0.1, 0.15)
        score += min(len(self.intensity_modifiers) * 0.05, 0.1)
        return min(score, 1.0)


class TextProcessor:
    """
    Advanced text preprocessing pipeline with feature extraction.
    
    Unlike basic cleaners, this retains sentiment-critical signals like
    capitalization patterns, elongation, and punctuation emphasis while
    cleaning noise. It also extracts meta-features that feed into the
    sarcasm and intensity detection modules.
    """

    # Sentiment-aware patterns
    EMOTICON_PATTERN = re.compile(
        r'(?:[:;=][-~]?[)D(P/\\|@])|(?:[)(D/\\|@][-~]?[:;=])|'
        r'<3|</3|[♥❤😊😢😡😂🤔🙄😏😤]'
    )
    URL_PATTERN = re.compile(r'https?://\S+|www\.\S+')
    EMAIL_PATTERN = re.compile(r'\S+@\S+\.\S+')
    MENTION_PATTERN = re.compile(r'@\w+')
    HASHTAG_PATTERN = re.compile(r'#(\w+)')
    ELONGATED_PATTERN = re.compile(r'(\w)\1{2,}')
    HTML_PATTERN = re.compile(r'<[^>]+>')
    MULTI_SPACE = re.compile(r'\s+')

    CONTRAST_WORDS = {
        'but', 'however', 'although', 'though', 'yet', 'nevertheless',
        'despite', 'whereas', 'while', 'except', 'instead', 'unfortunately',
        'on the other hand', 'in contrast'
    }

    NEGATION_WORDS = {
        'not', "n't", 'no', 'never', 'neither', 'nor', 'nothing',
        'nowhere', 'nobody', 'hardly', 'barely', 'scarcely', "doesn't",
        "don't", "won't", "wouldn't", "couldn't", "shouldn't", "isn't",
        "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't"
    }

    INTENSITY_MODIFIERS = {
        'very', 'extremely', 'incredibly', 'absolutely', 'totally',
        'completely', 'utterly', 'really', 'so', 'too', 'quite',
        'remarkably', 'especially', 'particularly', 'seriously',
        'deeply', 'highly', 'super', 'insanely', 'ridiculously'
    }

    def __init__(self, preserve_case: bool = False, max_length: int = 5000):
        self.preserve_case = preserve_case
        self.max_length = max_length
        logger.info("TextProcessor initialized")

    def process(self, text: str) -> TextFeatures:
        """
        Full preprocessing pipeline with feature extraction.
        Returns cleaned text AND meta-features for downstream analysis.
        """
        if not text or not text.strip():
            return TextFeatures(original_text=text, cleaned_text="")

        text = text[:self.max_length]
        features = self._extract_features(text)
        cleaned = self._clean_text(text)
        features.cleaned_text = cleaned
        features.word_count = len(cleaned.split())
        features.sentence_count = max(1, len(re.split(r'[.!?]+', cleaned)))

        return features

    def _extract_features(self, text: str) -> TextFeatures:
        """Extract sentiment-critical meta-features BEFORE cleaning."""
        features = TextFeatures(original_text=text, cleaned_text="")

        # Punctuation signals
        features.exclamation_count = text.count('!')
        features.question_count = text.count('?')

        # Capitalization ratio (strong emotion signal)
        alpha_chars = [c for c in text if c.isalpha()]
        if alpha_chars:
            features.caps_ratio = sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)

        # Elongated words (e.g., "sooooo", "amaziiing")
        features.elongated_words = self.ELONGATED_PATTERN.findall(text)

        # Emoticons
        features.emoticons = self.EMOTICON_PATTERN.findall(text)

        # Contrast signals ("food was great BUT service was bad")
        text_lower = text.lower()
        features.contrast_signals = [w for w in self.CONTRAST_WORDS if w in text_lower]

        # Negation detection
        words = text_lower.split()
        features.negation_count = sum(1 for w in words if w in self.NEGATION_WORDS)

        # Intensity modifiers
        features.intensity_modifiers = [w for w in words if w in self.INTENSITY_MODIFIERS]

        return features

    def _clean_text(self, text: str) -> str:
        """Clean text while preserving sentiment-critical information."""
        # Remove HTML tags
        text = self.HTML_PATTERN.sub(' ', text)

        # Remove URLs but note their presence
        text = self.URL_PATTERN.sub(' ', text)

        # Remove email addresses
        text = self.EMAIL_PATTERN.sub(' ', text)

        # Convert hashtags to words (#GreatService -> Great Service)
        text = self.HASHTAG_PATTERN.sub(r'\1', text)

        # Remove mentions
        text = self.MENTION_PATTERN.sub(' ', text)

        # Normalize unicode characters
        text = unicodedata.normalize('NFKD', text)

        # Reduce elongated characters but keep one repeat (sooooo -> soo)
        text = self.ELONGATED_PATTERN.sub(r'\1\1', text)

        # Normalize whitespace
        text = self.MULTI_SPACE.sub(' ', text).strip()

        # Case normalization (optional - sometimes case matters for sentiment)
        if not self.preserve_case:
            text = text.lower()

        return text

    def extract_sentences(self, text: str) -> list[str]:
        """Split text into sentences for sentence-level analysis."""
        # Simple but effective sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def extract_aspects(self, text: str) -> list[str]:
        """
        Extract potential aspect terms (nouns/noun phrases) from text.
        Used by the Aspect-Based Sentiment Analysis module.
        """
        cleaned = self._clean_text(text)
        # Simple noun-like extraction using patterns
        # In production, use spaCy NER/POS, but this avoids heavy dependency at init
        words = cleaned.split()

        # Common aspect indicators in reviews
        aspect_indicators = {
            'food', 'service', 'price', 'quality', 'delivery', 'staff',
            'atmosphere', 'design', 'battery', 'screen', 'camera',
            'performance', 'speed', 'support', 'interface', 'experience',
            'product', 'packaging', 'taste', 'comfort', 'durability',
            'value', 'location', 'cleanliness', 'ambiance', 'portion',
            'software', 'hardware', 'display', 'sound', 'build'
        }

        found_aspects = []
        for i, word in enumerate(words):
            if word.lower() in aspect_indicators:
                found_aspects.append(word.lower())

        return list(set(found_aspects)) if found_aspects else ['overall']
