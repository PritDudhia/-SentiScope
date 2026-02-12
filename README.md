# 🔬 SentiScope — Multi-Dimensional Sentiment Intelligence Platform

> **Beyond positive/negative.** SentiScope is a real-time sentiment intelligence system that analyzes text across 5 dimensions: granular sentiment, 28 emotions, sarcasm awareness, aspect-level breakdown, and explainable AI — providing a complete emotional intelligence profile for any text.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104%2B-009688.svg)](https://fastapi.tiangolo.com)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)](https://huggingface.co)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🎯 What Makes This Different?

| Feature | Basic Sentiment Tools | **SentiScope** |
|---|---|---|
| Sentiment | Positive / Negative / Neutral | **5-star granular** with sentence-level breakdown |
| Emotions | ❌ None | **28 fine-grained emotions** (GoEmotions) |
| Sarcasm | ❌ "Oh great" = Positive | **✅ Multi-signal sarcasm detection** |
| Aspects | ❌ One overall score | **Per-aspect sentiment** (food: 👍, service: 👎) |
| Explainability | ❌ Black box | **Word-level contributions** + counterfactuals |
| Visualization | ❌ Plain text | **DNA Fingerprint**, radar charts, heatmaps |
| Comparative | ❌ Single text | **Head-to-head entity comparison** |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     SentiScope Platform                          │
├──────────────────┬──────────────────┬───────────────────────────┤
│   Streamlit UI   │   FastAPI REST   │     Batch Processing      │
│   (Dashboard)    │   (API Server)   │     (Bulk Analysis)       │
├──────────────────┴──────────────────┴───────────────────────────┤
│                    Analysis Pipeline                             │
│  ┌──────────┐  ┌──────────┐  ┌─────────┐  ┌──────────────────┐ │
│  │Text      │→ │Sentiment │→ │Emotion  │→ │Sarcasm           │ │
│  │Processor │  │Analyzer  │  │Detector │  │Detector          │ │
│  │(Clean &  │  │(BERT     │  │(RoBERTa │  │(Multi-signal     │ │
│  │ Features)│  │ 5-star)  │  │ 28-emo) │  │ Linguistic+ML)   │ │
│  └──────────┘  └──────────┘  └─────────┘  └──────────────────┘ │
│  ┌──────────────────────┐  ┌────────────────────────────────┐   │
│  │Aspect-Based Analysis │  │Explainable AI (XAI)            │   │
│  │(Per-feature sentiment│  │(Word contributions,            │   │
│  │ with opinion mining) │  │ counterfactuals, heatmaps)     │   │
│  └──────────────────────┘  └────────────────────────────────┘   │
├─────────────────────────────────────────────────────────────────┤
│  SQLite (Async)  │  HuggingFace Transformers  │  Plotly Viz    │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Clone & Setup

```bash
git clone https://github.com/yourusername/sentiscope.git
cd sentiscope

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy environment config
cp .env.example .env
```

### 2. Run the Dashboard (Recommended for Demo)

```bash
python run.py dashboard
# Opens at http://localhost:8501
```

### 3. Run the API Server

```bash
python run.py api
# API docs at http://localhost:8000/docs
```

### 4. Run Both Together

```bash
python run.py both
```

---

## 📡 API Usage

### Full Analysis

```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "text": "The food was amazing but the service was terribly slow!",
    "include_emotions": true,
    "include_sarcasm": true,
    "include_aspects": true,
    "include_explanation": true,
    "domain": "restaurant"
  }'
```

### Response (Abbreviated)

```json
{
  "analysis_id": "a1b2c3d4e5f6g7h8",
  "sentiment": {
    "overall_score": 0.5234,
    "label": "Neutral",
    "star_rating": 3,
    "sentiment_flow": [0.82, 0.18],
    "sentiment_shifts": [{"position": 1, "delta": -0.64, "direction": "negative_shift"}]
  },
  "emotions": {
    "primary_emotion": "disappointment",
    "top_emotions": [{"emotion": "disappointment", "score": 0.72}, ...],
    "sentiment_dna": [...],
    "emotional_complexity": 0.6834
  },
  "sarcasm": {
    "is_sarcastic": false,
    "sarcasm_score": 0.12,
    "adjusted_sentiment": 0.0468
  },
  "aspects": {
    "aspects": [
      {"aspect": "food", "sentiment_score": 0.89, "label": "Very Positive"},
      {"aspect": "service", "sentiment_score": 0.21, "label": "Negative"}
    ],
    "has_mixed_sentiment": true,
    "strongest_positive": "food",
    "strongest_negative": "service"
  },
  "explainability": {
    "top_positive_words": [{"word": "amazing", "contribution": 0.18}],
    "top_negative_words": [{"word": "terribly", "contribution": -0.22}],
    "counterfactuals": [
      {"word_removed": "terribly", "explanation": "Removing 'terribly' would change sentiment from 0.52 to 0.74 (more positive)"}
    ]
  },
  "processing_time_ms": 342.5
}
```

### Batch Analysis

```bash
curl -X POST http://localhost:8000/api/v1/batch \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "Amazing product, love it!",
      "Terrible quality, broke in 2 days",
      "It is okay, does the job"
    ]
  }'
```

### Comparative Analysis

```bash
curl -X POST http://localhost:8000/api/v1/compare \
  -H "Content-Type: application/json" \
  -d '{
    "texts": {
      "iPhone": "Amazing camera but battery drains fast",
      "Samsung": "Great battery life and beautiful screen"
    },
    "domain": "product"
  }'
```

---

## 🧠 Models & Techniques

| Module | Model/Technique | Purpose |
|---|---|---|
| **Sentiment** | `nlptown/bert-base-multilingual-uncased-sentiment` | 5-star sentiment classification |
| **Emotions** | `SamLowe/roberta-base-go_emotions` | 28-emotion detection (GoEmotions) |
| **Sarcasm** | Multi-signal ensemble | Pattern matching + incongruence + features + ML |
| **Aspects** | BERT + lexicon-based extraction | Per-aspect sentiment with context windows |
| **XAI** | Occlusion-based attribution | Word-level contribution analysis |

### Sarcasm Detection — Multi-Signal Approach

```
Signal 1: Linguistic Patterns     → "Oh great", "yeah right", "how lovely"
Signal 2: Semantic Incongruence   → Positive words + Negative context
Signal 3: Stylistic Features      → ALL CAPS, elongation, excessive punctuation
Signal 4: Model-based Proxy       → Confidence distribution analysis
         ↓
    Weighted Voting → Sarcasm Score (0-1) → Sentiment Adjustment
```

---

## 📊 Key Features Deep-Dive

### 🧬 Sentiment DNA Fingerprint
A unique radial visualization of all 28 emotions, creating a visual "fingerprint" unique to each text's emotional profile. Like a DNA sequence for emotions.

### 💡 Explainable AI (XAI)
- **Word-level attribution**: Which words push sentiment positive or negative
- **Counterfactual analysis**: "If you remove 'terrible', the score would change from 0.3 to 0.7"
- **Color-coded heatmaps**: Visual contribution mapping

### 📈 Sentiment Flow Analysis
Tracks how sentiment changes across sentences in a document, detecting **shift points** where the author's tone changes dramatically.

### ⚔️ Comparative Intelligence
Compare multiple entities (brands, products) head-to-head across sentiment, emotions, and individual aspects.

---

## 📁 Project Structure

```
sentiment_Analysis_system/
├── config/
│   └── settings.py              # Centralized Pydantic configuration
├── src/
│   ├── preprocessing/
│   │   └── text_processor.py    # Advanced text cleaning + feature extraction
│   ├── models/
│   │   ├── sentiment_analyzer.py  # BERT 5-star sentiment + flow tracking
│   │   ├── emotion_detector.py    # 28-emotion GoEmotions + DNA fingerprint
│   │   ├── sarcasm_detector.py    # Multi-signal sarcasm detection
│   │   ├── aspect_analyzer.py     # Aspect-based sentiment (ABSA)
│   │   └── explainer.py           # XAI word-level explanations
│   ├── api/
│   │   ├── main.py              # FastAPI application
│   │   ├── schemas.py           # Pydantic request/response models
│   │   └── routes/
│   │       ├── analysis.py      # Single analysis endpoints
│   │       └── batch.py         # Batch & comparative endpoints
│   └── database/
│       ├── models.py            # SQLAlchemy ORM models
│       └── database.py          # Async database connection
├── dashboard/
│   └── app.py                   # Streamlit interactive dashboard
├── tests/
│   ├── test_preprocessing.py    # Preprocessing tests
│   ├── test_models.py           # Model unit tests
│   └── test_api.py              # API integration tests
├── data/
│   └── sample_reviews.csv       # 25 sample reviews for testing
├── requirements.txt
├── run.py                       # Application runner
└── README.md
```

---

## 🧪 Testing

```bash
# Run unit tests (no model download needed)
pytest tests/test_preprocessing.py tests/test_models.py -v

# Run all tests including integration (will download models)
pytest -v

# Run with coverage
pytest --cov=src --cov-report=html -v
```

---

## 🎤 Interview Talking Points

When presenting this project, emphasize:

1. **"Most sentiment systems give you positive/negative. SentiScope provides a complete emotional intelligence profile across 5 dimensions."**

2. **"The sarcasm detection uses a novel multi-signal approach — linguistic patterns, semantic incongruence, stylistic features, and ML-based signals combined through weighted voting."**

3. **"The Explainable AI module shows exactly WHY the model made its prediction using occlusion-based word attribution and counterfactual reasoning."**

4. **"Aspect-based analysis provides actionable insights — not just 'this review is negative' but specifically 'food is positive, service is negative, price is neutral.'"**

5. **"The Sentiment DNA Fingerprint creates a unique visual signature for any text's emotional profile across 28 emotions."**

---

## 🛠️ Tech Stack

- **Backend**: Python 3.10+, FastAPI, SQLAlchemy (async)
- **ML/NLP**: HuggingFace Transformers, PyTorch, BERT, RoBERTa
- **Dashboard**: Streamlit, Plotly
- **Testing**: pytest, httpx
- **Architecture**: Modular pipeline, lazy-loaded models, async I/O

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">
  <b>Built with 🧠 for Co-op Interview Preparation</b><br>
  <i>SentiScope — Because sentiment is more than just positive or negative.</i>
</p>
