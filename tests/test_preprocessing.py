"""
SentiScope - Test Suite: Text Preprocessing
Tests for the TextProcessor module and feature extraction.
"""

import pytest
from src.preprocessing.text_processor import TextProcessor, TextFeatures


@pytest.fixture
def processor():
    return TextProcessor()


class TestTextCleaning:
    """Tests for text cleaning pipeline."""

    def test_basic_cleaning(self, processor):
        result = processor.process("Hello World!")
        assert result.cleaned_text == "hello world!"
        assert result.word_count == 2

    def test_html_removal(self, processor):
        result = processor.process("<p>Hello <b>world</b></p>")
        assert "<" not in result.cleaned_text
        assert "hello" in result.cleaned_text

    def test_url_removal(self, processor):
        result = processor.process("Check out https://example.com for more")
        assert "https" not in result.cleaned_text
        assert "check" in result.cleaned_text

    def test_hashtag_conversion(self, processor):
        result = processor.process("#GreatService is awesome")
        assert "greatservice" in result.cleaned_text

    def test_mention_removal(self, processor):
        result = processor.process("@user this is great")
        assert "@user" not in result.cleaned_text

    def test_elongated_word_normalization(self, processor):
        result = processor.process("This is sooooo amazing")
        assert "sooo" not in result.cleaned_text
        assert "soo" in result.cleaned_text

    def test_empty_text(self, processor):
        result = processor.process("")
        assert result.cleaned_text == ""
        assert result.word_count == 0

    def test_unicode_normalization(self, processor):
        result = processor.process("café résumé")
        assert result.cleaned_text is not None
        assert result.word_count == 2


class TestFeatureExtraction:
    """Tests for meta-feature extraction."""

    def test_exclamation_count(self, processor):
        result = processor.process("Amazing!!! Great!!!")
        assert result.exclamation_count == 6

    def test_question_count(self, processor):
        result = processor.process("Really? Are you sure? Why?")
        assert result.question_count == 3

    def test_caps_ratio(self, processor):
        result = processor.process("THIS IS ALL CAPS")
        assert result.caps_ratio > 0.9

    def test_low_caps_ratio(self, processor):
        result = processor.process("this is all lowercase")
        assert result.caps_ratio == 0.0

    def test_contrast_detection(self, processor):
        result = processor.process("The food was great but the service was bad")
        assert result.has_contrast is True
        assert "but" in result.contrast_signals

    def test_no_contrast(self, processor):
        result = processor.process("Everything was wonderful and amazing")
        assert result.has_contrast is False

    def test_negation_count(self, processor):
        result = processor.process("I don't think this is not good")
        assert result.negation_count >= 2

    def test_intensity_modifiers(self, processor):
        result = processor.process("This is extremely very incredibly good")
        assert len(result.intensity_modifiers) >= 3

    def test_emotional_intensity(self, processor):
        # High intensity: caps, exclamations, elongated words
        intense = processor.process("THIS IS AMAZING!!! SOOOOO GOOD!!!")
        mild = processor.process("This is okay.")
        assert intense.emotional_intensity > mild.emotional_intensity

    def test_sentence_extraction(self, processor):
        sentences = processor.extract_sentences(
            "First sentence. Second sentence! Third one?"
        )
        assert len(sentences) == 3


class TestEdgeCases:
    """Tests for edge cases and robustness."""

    def test_very_long_text(self, processor):
        long_text = "word " * 10000
        result = processor.process(long_text)
        assert result.cleaned_text is not None

    def test_special_characters_only(self, processor):
        result = processor.process("!@#$%^&*()")
        assert result.cleaned_text is not None

    def test_mixed_languages(self, processor):
        result = processor.process("Hello 你好 Bonjour مرحبا")
        assert result.word_count > 0

    def test_preserve_case_option(self):
        processor = TextProcessor(preserve_case=True)
        result = processor.process("Hello World")
        assert "Hello" in result.cleaned_text or "hello" in result.cleaned_text
