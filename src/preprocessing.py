"""Text and label preparation shared by training and inference."""

from __future__ import annotations

import html
import re

import pandas as pd

SENTIMENT_BY_STARS = {
    1: "negative",
    2: "negative",
    3: "neutral",
    4: "positive",
    5: "positive",
}


def clean_text(text: object) -> str:
    """Normalize markup and whitespace without discarding negation or punctuation."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def sentiment_from_stars(stars: object) -> str | None:
    """Map the five-point rating to negative, neutral, or positive sentiment."""
    try:
        return SENTIMENT_BY_STARS.get(int(stars))
    except (TypeError, ValueError):
        return None


def prepare_reviews(frame: pd.DataFrame) -> pd.DataFrame:
    """Return valid review rows with normalized text and derived sentiment."""
    required = {"review_id", "review_body", "stars", "product_category"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    prepared = frame.loc[:, sorted(required)].copy()
    prepared["review_body"] = prepared["review_body"].map(clean_text)
    prepared["sentiment"] = prepared["stars"].map(sentiment_from_stars)
    prepared["product_category"] = (
        prepared["product_category"].astype("string").str.strip().str.lower()
    )
    prepared = prepared.dropna(subset=["sentiment", "product_category"])
    prepared = prepared.loc[prepared["review_body"].str.len() > 0]
    prepared = prepared.drop_duplicates(subset="review_id", keep="first")
    return prepared.reset_index(drop=True)

