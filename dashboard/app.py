"""
SentiScope - Interactive Dashboard
Beautiful Streamlit-based dashboard for real-time sentiment intelligence.

Features:
- Real-time text analysis with multi-dimensional results
- Sentiment DNA Fingerprint visualization
- Emotion radar chart
- Word-level explainability heatmap
- Aspect comparison bar charts
- Sentiment flow timeline
- Batch analysis with aggregate stats
- Comparative brand analysis
"""

import sys
import os
import time
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing.text_processor import TextProcessor
from src.models.sentiment_analyzer import SentimentAnalyzer
from src.models.emotion_detector import EmotionDetector
from src.models.sarcasm_detector import SarcasmDetector
from src.models.aspect_analyzer import AspectAnalyzer
from src.models.explainer import SentimentExplainer

# ──────────────── Page Configuration ────────────────
st.set_page_config(
    page_title="SentiScope - Sentiment Intelligence",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────── Custom CSS ────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0;
    }
    .sub-header {
        text-align: center;
        color: #888;
        font-size: 1.1rem;
        margin-top: -10px;
        margin-bottom: 20px;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea22 0%, #764ba222 100%);
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #667eea33;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
    }
    .sarcasm-alert {
        background-color: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
    }
    .positive-badge { color: #2ecc71; font-weight: bold; }
    .negative-badge { color: #e74c3c; font-weight: bold; }
    .neutral-badge { color: #f39c12; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


# ──────────────── Initialize Models (Cached) ────────────────
@st.cache_resource
def load_models():
    """Load all ML models (cached across sessions)."""
    return {
        "text_processor": TextProcessor(),
        "sentiment": SentimentAnalyzer(),
        "emotion": EmotionDetector(),
        "sarcasm": SarcasmDetector(),
        "aspect": AspectAnalyzer(),
        "explainer": SentimentExplainer()
    }


# ──────────────── Visualization Functions ────────────────

def create_sentiment_gauge(score: float, label: str) -> go.Figure:
    """Create a beautiful gauge chart for overall sentiment."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score * 100,
        title={'text': f"Sentiment: {label}", 'font': {'size': 20}},
        number={'suffix': '%', 'font': {'size': 40}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1},
            'bar': {'color': "rgba(102, 126, 234, 0.8)"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 20], 'color': '#e74c3c'},
                {'range': [20, 40], 'color': '#e67e22'},
                {'range': [40, 60], 'color': '#f1c40f'},
                {'range': [60, 80], 'color': '#2ecc71'},
                {'range': [80, 100], 'color': '#27ae60'},
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': score * 100
            }
        }
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=60, b=20))
    return fig


def create_emotion_radar(top_emotions: list[dict]) -> go.Figure:
    """Create a radar chart of top emotions."""
    emotions = [e['emotion'].title() for e in top_emotions]
    scores = [e['score'] * 100 for e in top_emotions]

    # Close the polygon
    emotions += [emotions[0]]
    scores += [scores[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=scores,
        theta=emotions,
        fill='toself',
        fillcolor='rgba(102, 126, 234, 0.3)',
        line=dict(color='#667eea', width=2),
        name='Emotion Intensity'
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100]),
            bgcolor='rgba(0,0,0,0)'
        ),
        showlegend=False,
        height=350,
        margin=dict(l=40, r=40, t=40, b=40)
    )
    return fig


def create_sentiment_dna(dna_data: list[dict]) -> go.Figure:
    """
    Create the Sentiment DNA Fingerprint visualization.
    This is a unique radial visualization showing all 28 emotions
    in a circular pattern - like an emotional fingerprint.
    """
    # Filter to significant emotions
    significant = [d for d in dna_data if d['score'] > 0.05][:20]

    if not significant:
        significant = dna_data[:10]

    emotions = [d['emotion'].title() for d in significant]
    scores = [d['score'] * 100 for d in significant]
    colors = [d['color'] for d in significant]
    categories = [d['category'] for d in significant]

    fig = go.Figure()

    # Create bars in a radial pattern
    fig.add_trace(go.Barpolar(
        r=scores,
        theta=emotions,
        marker=dict(
            color=colors,
            line=dict(color='white', width=1)
        ),
        opacity=0.85,
        name='Emotion Intensity'
    ))

    fig.update_layout(
        title=dict(text="🧬 Sentiment DNA Fingerprint", x=0.5, font=dict(size=16)),
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, max(scores) * 1.2] if scores else [0, 100],
                showticklabels=False,
                gridcolor='rgba(128,128,128,0.2)'
            ),
            angularaxis=dict(
                tickfont=dict(size=10),
                rotation=90
            ),
            bgcolor='rgba(0,0,0,0)'
        ),
        showlegend=False,
        height=450,
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig


def create_word_heatmap(heatmap_data: list[dict]) -> go.Figure:
    """Create a word-level contribution heatmap."""
    if not heatmap_data:
        return go.Figure()

    words = [d['word'] for d in heatmap_data]
    values = [d['value'] for d in heatmap_data]
    colors_list = [d['color'] for d in heatmap_data]

    fig = go.Figure(go.Bar(
        x=words,
        y=values,
        marker=dict(color=colors_list),
        text=[f"{v:+.2f}" for v in values],
        textposition='outside',
        hovertemplate='<b>%{x}</b><br>Contribution: %{y:.3f}<extra></extra>'
    ))

    fig.update_layout(
        title="💡 Word-Level Sentiment Contributions",
        xaxis_title="Words",
        yaxis_title="Contribution (+ positive, - negative)",
        height=350,
        margin=dict(l=40, r=40, t=60, b=80),
        xaxis_tickangle=-45,
        plot_bgcolor='rgba(0,0,0,0)',
        yaxis_zeroline=True,
        yaxis_zerolinewidth=2,
        yaxis_zerolinecolor='gray'
    )
    return fig


def create_aspect_chart(aspects: list[dict]) -> go.Figure:
    """Create aspect-based sentiment comparison chart."""
    aspect_names = [a['aspect'].title() for a in aspects]
    scores = [a['sentiment_score'] * 100 for a in aspects]
    colors = ['#2ecc71' if s >= 60 else '#e74c3c' if s < 40 else '#f39c12' for s in scores]

    fig = go.Figure(go.Bar(
        x=aspect_names,
        y=scores,
        marker=dict(
            color=colors,
            line=dict(width=1, color='white')
        ),
        text=[f"{s:.0f}%" for s in scores],
        textposition='outside'
    ))

    fig.add_hline(y=50, line_dash="dash", line_color="gray",
                  annotation_text="Neutral", annotation_position="bottom right")

    fig.update_layout(
        title="🔍 Aspect-Based Sentiment",
        xaxis_title="Aspects",
        yaxis_title="Sentiment Score (%)",
        yaxis_range=[0, 110],
        height=350,
        margin=dict(l=40, r=40, t=60, b=40),
        plot_bgcolor='rgba(0,0,0,0)'
    )
    return fig


def create_sentiment_flow(flow: list[float], sentences: list[dict]) -> go.Figure:
    """Create sentiment flow timeline showing how sentiment changes."""
    if not flow:
        return go.Figure()

    x = list(range(1, len(flow) + 1))
    y = [s * 100 for s in flow]
    labels = [s.get('sentence', f'Sentence {i+1}')[:50] + '...' for i, s in enumerate(sentences)]

    fig = go.Figure()

    # Add gradient fill
    fig.add_trace(go.Scatter(
        x=x, y=y,
        mode='lines+markers',
        line=dict(color='#667eea', width=3),
        marker=dict(size=10, color='#764ba2', line=dict(width=2, color='white')),
        fill='tozeroy',
        fillcolor='rgba(102, 126, 234, 0.1)',
        text=labels,
        hovertemplate='<b>Sentence %{x}</b><br>Sentiment: %{y:.1f}%<br>%{text}<extra></extra>'
    ))

    fig.add_hline(y=50, line_dash="dash", line_color="gray", opacity=0.5)

    fig.update_layout(
        title="📈 Sentiment Flow (How sentiment changes through text)",
        xaxis_title="Sentence",
        yaxis_title="Sentiment (%)",
        yaxis_range=[0, 100],
        height=300,
        margin=dict(l=40, r=40, t=60, b=40),
        plot_bgcolor='rgba(0,0,0,0)'
    )
    return fig


# ──────────────── Main Application ────────────────

def main():
    # Header
    st.markdown('<h1 class="main-header">🔬 SentiScope</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Multi-Dimensional Sentiment Intelligence Platform</p>', unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/artificial-intelligence.png", width=80)
        st.markdown("### Analysis Options")

        include_emotions = st.checkbox("🧠 28-Emotion Detection", value=True)
        include_sarcasm = st.checkbox("😏 Sarcasm Detection", value=True)
        include_aspects = st.checkbox("🔍 Aspect-Based Analysis", value=True)
        include_explain = st.checkbox("💡 Explainability (XAI)", value=True)

        domain = st.selectbox("📂 Domain", ["general", "restaurant", "product"])

        st.markdown("---")
        st.markdown("### About")
        st.markdown("""
        **SentiScope** analyzes text across 5 dimensions:
        1. **Sentiment** — 5-star granular scoring
        2. **Emotions** — 28 fine-grained emotions
        3. **Sarcasm** — Multi-signal detection
        4. **Aspects** — Per-feature sentiment
        5. **XAI** — Why the prediction was made
        """)

    # Load models
    with st.spinner("Loading AI models (first time may take a minute)..."):
        models = load_models()

    # Main tabs
    tab1, tab2, tab3 = st.tabs(["🔬 Single Analysis", "📦 Batch Analysis", "⚔️ Compare"])

    # ──── Tab 1: Single Analysis ────
    with tab1:
        # Pending example loaded via callback (set before widget renders)
        if '_pending_example' in st.session_state:
            st.session_state['analysis_text'] = st.session_state.pop('_pending_example')

        def _set_example(txt):
            st.session_state['_pending_example'] = txt

        col1, col2 = st.columns([3, 1])
        with col1:
            text_input = st.text_area(
                "Enter text to analyze:",
                height=120,
                placeholder="Type or paste any text — a review, tweet, feedback, article...\n\nTry: 'Oh great, another Monday morning meeting that could have been an email. The coffee is fantastic though!'",
                key="analysis_text"
            )
        with col2:
            st.markdown("#### Quick Examples")
            examples = {
                "😊 Positive Review": "This restaurant is absolutely amazing! The food was fresh and delicious, the staff was incredibly friendly, and the atmosphere was perfect for a date night.",
                "😡 Negative Review": "Worst experience ever. The food was cold, service was painfully slow, and they overcharged us. Never going back.",
                "😏 Sarcastic": "Oh wonderful, my flight is delayed 5 hours. What a perfect start to my vacation! The airline's customer service was just brilliant - they told me to wait.",
                "🔀 Mixed Aspects": "The camera on this phone is absolutely stunning with incredible detail. However, the battery life is terrible and the software is buggy and frustrating to use.",
                "📝 Complex": "I was initially skeptical about this product based on the negative reviews, but I'm pleasantly surprised. The build quality is excellent although the price is a bit steep. Customer support was responsive when I had questions."
            }
            for label, example_text in examples.items():
                st.button(label, use_container_width=True, on_click=_set_example, args=(example_text,))

        if st.button("🔬 Analyze", type="primary", use_container_width=True) and text_input:
            start_time = time.perf_counter()

            with st.spinner("Analyzing..."):
                # Preprocess
                text_features = models["text_processor"].process(text_input)

                # Sentiment (contrast-aware)
                sentiment = models["sentiment"].analyze(
                    text_features.cleaned_text,
                    sentences=models["text_processor"].extract_sentences(text_input),
                    text_features=text_features
                )
                shifts = models["sentiment"].get_sentiment_shift_points(sentiment.sentiment_flow)

                # Optional analyses
                emotions = models["emotion"].detect(text_features.cleaned_text) if include_emotions else None
                sarcasm = models["sarcasm"].detect(text_input, text_features, sentiment.overall_score) if include_sarcasm else None
                aspects = models["aspect"].analyze(text_input, domain=domain) if include_aspects else None
                explanation = models["explainer"].explain(text_features.cleaned_text) if include_explain else None

            elapsed = (time.perf_counter() - start_time) * 1000

            # ──── Results Display ────
            st.markdown("---")
            st.markdown(f"*Analysis completed in {elapsed:.0f}ms*")

            # Sarcasm Alert (if detected)
            if sarcasm and sarcasm.is_sarcastic:
                st.warning(f"😏 **Sarcasm Detected!** {sarcasm.explanation}")

            # Top metrics row
            met1, met2, met3, met4 = st.columns(4)
            with met1:
                color = "normal" if sentiment.overall_score >= 0.4 else "inverse"
                st.metric("Sentiment Score", f"{sentiment.overall_score:.0%}",
                          delta=f"{'⭐' * sentiment.star_rating}")
            with met2:
                if emotions:
                    st.metric("Primary Emotion", emotions.primary_emotion.title(),
                              delta=f"{emotions.primary_score:.0%}")
            with met3:
                if sarcasm:
                    icon = "⚠️" if sarcasm.is_sarcastic else "✅"
                    st.metric("Sarcasm", f"{icon} {sarcasm.sarcasm_score:.0%}",
                              delta="Detected" if sarcasm.is_sarcastic else "None")
            with met4:
                if emotions:
                    st.metric("Emotional Complexity",
                              f"{emotions.emotional_complexity:.0%}",
                              delta=emotions.emotion_category.title())

            # Visualization tabs
            viz_tabs = st.tabs(["📊 Sentiment", "🧬 DNA Fingerprint", "🧠 Emotions",
                                "🔍 Aspects", "💡 Explainability", "📈 Flow"])

            with viz_tabs[0]:  # Sentiment
                c1, c2 = st.columns(2)
                with c1:
                    st.plotly_chart(
                        create_sentiment_gauge(sentiment.overall_score, sentiment.label),
                        use_container_width=True
                    )
                with c2:
                    st.markdown("#### Star Rating Distribution")
                    star_df = pd.DataFrame([
                        {"Stars": f"{'⭐' * i} ({i})", "Probability": v}
                        for i, (k, v) in enumerate(sentiment.scores_by_star.items(), 1)
                    ])
                    st.bar_chart(star_df.set_index("Stars"))

                if sentiment.sentence_sentiments:
                    st.markdown("#### Sentence-Level Breakdown")
                    for s in sentiment.sentence_sentiments:
                        score_pct = s['score'] * 100
                        bar_color = "🟢" if score_pct >= 60 else "🔴" if score_pct < 40 else "🟡"
                        st.markdown(f"{bar_color} **{s['label']}** ({score_pct:.0f}%) — _{s['sentence'][:100]}_")

            with viz_tabs[1]:  # DNA Fingerprint
                if emotions:
                    st.plotly_chart(
                        create_sentiment_dna(emotions.sentiment_dna),
                        use_container_width=True
                    )
                    st.caption("Each spike represents one of 28 emotions. The pattern is "
                               "unique to this text's emotional profile — a 'fingerprint' "
                               "of its emotional content.")
                else:
                    st.info("Enable 28-Emotion Detection in sidebar to see DNA Fingerprint")

            with viz_tabs[2]:  # Emotions
                if emotions:
                    c1, c2 = st.columns(2)
                    with c1:
                        st.plotly_chart(
                            create_emotion_radar(emotions.top_emotions),
                            use_container_width=True
                        )
                    with c2:
                        st.markdown("#### Emotion Details")
                        st.markdown(f"**Category:** {emotions.emotion_category.title()}")
                        st.markdown(f"**Valence:** {emotions.valence:+.2f} "
                                    f"({'Positive' if emotions.valence > 0 else 'Negative'})")
                        st.markdown(f"**Complexity:** {emotions.emotional_complexity:.0%}")
                        st.markdown("---")
                        for e in emotions.top_emotions:
                            pct = e['score'] * 100
                            st.progress(min(e['score'], 1.0),
                                        text=f"{e['emotion'].title()}: {pct:.1f}%")
                else:
                    st.info("Enable 28-Emotion Detection in sidebar")

            with viz_tabs[3]:  # Aspects
                if aspects and aspects.aspects:
                    st.plotly_chart(
                        create_aspect_chart([{
                            'aspect': a.aspect,
                            'sentiment_score': a.sentiment_score
                        } for a in aspects.aspects]),
                        use_container_width=True
                    )

                    if aspects.has_mixed_sentiment:
                        st.info(f"📊 **Mixed sentiment detected!** "
                                f"Best aspect: **{aspects.strongest_positive}** | "
                                f"Worst aspect: **{aspects.strongest_negative}**")

                    st.markdown("#### Aspect Details")
                    for a in aspects.aspects:
                        with st.expander(f"{'🟢' if a.sentiment_score >= 0.6 else '🔴' if a.sentiment_score < 0.4 else '🟡'} {a.aspect.title()} — {a.label} ({a.sentiment_score:.0%})"):
                            st.markdown(f"**Confidence:** {a.confidence:.0%}")
                            st.markdown(f"**Opinion words:** {', '.join(a.opinion_words) if a.opinion_words else 'None identified'}")
                            st.markdown(f"**Context:** _{a.context_snippet[:200]}_")
                else:
                    st.info("Enable Aspect-Based Analysis in sidebar, or no specific aspects found")

            with viz_tabs[4]:  # Explainability
                if explanation:
                    st.plotly_chart(
                        create_word_heatmap(explanation.heatmap_data),
                        use_container_width=True
                    )

                    st.markdown(f"📝 **Summary:** {explanation.explanation_summary}")

                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("#### 🟢 Top Positive Drivers")
                        for w in explanation.top_positive_words:
                            st.markdown(f"- **{w['word']}** (+{w['contribution']:.3f})")
                    with c2:
                        st.markdown("#### 🔴 Top Negative Drivers")
                        for w in explanation.top_negative_words:
                            st.markdown(f"- **{w['word']}** ({w['contribution']:.3f})")

                    if explanation.counterfactuals:
                        st.markdown("#### 🔮 Counterfactual Analysis")
                        st.caption("What would happen if specific words were removed?")
                        for cf in explanation.counterfactuals:
                            direction = "📈" if cf['score_change'] > 0 else "📉"
                            st.markdown(f"{direction} {cf['explanation']}")
                else:
                    st.info("Enable Explainability (XAI) in sidebar")

            with viz_tabs[5]:  # Sentiment Flow
                if sentiment.sentiment_flow:
                    st.plotly_chart(
                        create_sentiment_flow(
                            sentiment.sentiment_flow,
                            sentiment.sentence_sentiments
                        ),
                        use_container_width=True
                    )

                    if shifts:
                        st.markdown("#### ⚡ Sentiment Shift Points")
                        for s in shifts:
                            direction = "📈 Positive shift" if s['direction'] == 'positive_shift' else "📉 Negative shift"
                            st.markdown(f"{direction} at sentence {s['position']}: "
                                        f"{s['from_score']:.0%} → {s['to_score']:.0%} "
                                        f"(Δ{s['delta']:+.0%})")
                else:
                    st.info("Add more sentences to see sentiment flow")

    # ──── Tab 2: Batch Analysis ────
    with tab2:
        st.markdown("### 📦 Batch Sentiment Analysis")
        st.markdown("Analyze multiple texts at once. Enter one text per line.")

        batch_input = st.text_area(
            "Enter texts (one per line):",
            height=200,
            placeholder="This product is amazing!\nTerrible customer service, very disappointed\nIt's okay, nothing special\nAbsolutely love the new features!",
        )

        if st.button("📦 Analyze Batch", type="primary") and batch_input:
            texts = [t.strip() for t in batch_input.split('\n') if t.strip()]

            if len(texts) < 2:
                st.warning("Please enter at least 2 texts")
            else:
                with st.spinner(f"Analyzing {len(texts)} texts..."):
                    results = []
                    progress = st.progress(0)
                    for i, text in enumerate(texts):
                        features = models["text_processor"].process(text)
                        sentiment = models["sentiment"].analyze(features.cleaned_text, text_features=features)
                        emotions = models["emotion"].detect(features.cleaned_text)
                        results.append({
                            "Text": text[:80] + "..." if len(text) > 80 else text,
                            "Score": sentiment.overall_score,
                            "Label": sentiment.label,
                            "Stars": sentiment.star_rating,
                            "Emotion": emotions.primary_emotion.title(),
                            "Valence": emotions.valence
                        })
                        progress.progress((i + 1) / len(texts))

                df = pd.DataFrame(results)

                # Aggregate metrics
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.metric("Avg Sentiment", f"{df['Score'].mean():.0%}")
                with m2:
                    st.metric("Positive", f"{(df['Score'] >= 0.6).sum()}/{len(df)}")
                with m3:
                    st.metric("Negative", f"{(df['Score'] < 0.4).sum()}/{len(df)}")
                with m4:
                    st.metric("Top Emotion", df['Emotion'].mode().iloc[0])

                # Results table
                st.dataframe(df, use_container_width=True, hide_index=True)

                # Distribution chart
                fig = px.histogram(df, x="Score", nbins=20, color="Label",
                                   title="Sentiment Score Distribution",
                                   color_discrete_map={
                                       "Very Positive": "#27ae60",
                                       "Positive": "#2ecc71",
                                       "Neutral": "#f39c12",
                                       "Negative": "#e74c3c",
                                       "Very Negative": "#c0392b"
                                   })
                st.plotly_chart(fig, use_container_width=True)

    # ──── Tab 3: Comparative Analysis ────
    with tab3:
        st.markdown("### ⚔️ Comparative Sentiment Analysis")
        st.markdown("Compare sentiment profiles of two or more entities (brands, products, etc.)")

        n_entities = st.slider("Number of entities to compare", 2, 4, 2)

        entities = {}
        cols = st.columns(n_entities)
        for i, col in enumerate(cols):
            with col:
                name = st.text_input(f"Entity {i+1} Name", value=f"Entity {i+1}", key=f"name_{i}")
                text = st.text_area(
                    f"Review/text for {name}",
                    height=120,
                    key=f"text_{i}",
                    placeholder=f"Enter review or feedback for {name}..."
                )
                if name and text:
                    entities[name] = text

        if st.button("⚔️ Compare", type="primary") and len(entities) >= 2:
            with st.spinner("Comparing..."):
                comparison_results = {}
                for name, text in entities.items():
                    features = models["text_processor"].process(text)
                    sentiment = models["sentiment"].analyze(features.cleaned_text, text_features=features)
                    emotions = models["emotion"].detect(features.cleaned_text)
                    aspects = models["aspect"].analyze(text, domain=domain)

                    comparison_results[name] = {
                        "sentiment": sentiment.overall_score,
                        "label": sentiment.label,
                        "stars": sentiment.star_rating,
                        "emotion": emotions.primary_emotion,
                        "valence": emotions.valence,
                        "aspects": {a.aspect: a.sentiment_score for a in aspects.aspects}
                    }

            # Comparison visualization
            names = list(comparison_results.keys())
            scores = [comparison_results[n]["sentiment"] * 100 for n in names]
            valences = [comparison_results[n]["valence"] for n in names]

            c1, c2 = st.columns(2)
            with c1:
                fig = go.Figure(go.Bar(
                    x=names, y=scores,
                    marker_color=['#667eea', '#764ba2', '#e74c3c', '#2ecc71'][:len(names)],
                    text=[f"{s:.0f}%" for s in scores],
                    textposition='outside'
                ))
                fig.update_layout(title="Sentiment Comparison", yaxis_range=[0, 110], height=350)
                st.plotly_chart(fig, use_container_width=True)

            with c2:
                # Aspect comparison
                all_aspects = set()
                for data in comparison_results.values():
                    all_aspects.update(data["aspects"].keys())

                if all_aspects:
                    aspect_df_data = []
                    for aspect in all_aspects:
                        for name in names:
                            score = comparison_results[name]["aspects"].get(aspect, 0.5)
                            aspect_df_data.append({
                                "Aspect": aspect.title(),
                                "Entity": name,
                                "Score": score * 100
                            })
                    aspect_df = pd.DataFrame(aspect_df_data)
                    fig = px.bar(aspect_df, x="Aspect", y="Score", color="Entity",
                                 barmode="group", title="Aspect Comparison",
                                 color_discrete_sequence=['#667eea', '#764ba2', '#e74c3c', '#2ecc71'])
                    fig.update_layout(height=350, yaxis_range=[0, 110])
                    st.plotly_chart(fig, use_container_width=True)

            # Winner announcement
            winner_name = max(names, key=lambda n: comparison_results[n]["sentiment"])
            st.success(f"🏆 **{winner_name}** has the highest overall sentiment score!")


if __name__ == "__main__":
    main()
