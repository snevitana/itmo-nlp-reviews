"""Combine sentiment, category, NER, and extractive summarization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from src.ner import extract_entities
from src.preprocessing import clean_text
from src.summarization import summarize

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def load_models(model_dir: Path = MODEL_DIR) -> tuple[Any, Any]:
    """Load trained sentiment and category bundles."""
    sentiment = joblib.load(model_dir / "sentiment.joblib")["pipeline"]
    category = joblib.load(model_dir / "category.joblib")["pipeline"]
    return sentiment, category


def analyze_review(text: str, model_dir: Path = MODEL_DIR) -> dict[str, object]:
    """Analyze a single review and return a JSON-serializable result."""
    normalized = clean_text(text)
    if not normalized:
        raise ValueError("Review text must not be empty")

    sentiment_model, category_model = load_models(model_dir)
    sentiment = str(sentiment_model.predict([normalized])[0])
    return {
        "sentiment": sentiment,
        "category": str(category_model.predict([normalized])[0]),
        "entities": extract_entities(normalized),
        "summary": summarize(normalized),
    }

