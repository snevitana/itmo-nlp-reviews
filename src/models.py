"""Reproducible text-classification pipelines."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def make_pipeline(classifier: object) -> Pipeline:
    """Build a word n-gram TF-IDF pipeline with its classifier."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=60_000,
                    sublinear_tf=True,
                ),
            ),
            ("classifier", classifier),
        ]
    )


def sentiment_candidates() -> dict[str, tuple[Pipeline, dict[str, list[object]]]]:
    """Return a baseline and search spaces for three distinct algorithms."""
    return {
        "LogisticRegression": (
            make_pipeline(LogisticRegression(max_iter=1_000, random_state=42)),
            {"classifier__C": [0.5, 1.0, 2.0]},
        ),
        "MultinomialNB": (
            make_pipeline(MultinomialNB()),
            {"classifier__alpha": [0.1, 0.5, 1.0]},
        ),
        "LinearSVC": (
            make_pipeline(LinearSVC(random_state=42)),
            {"classifier__C": [0.5, 1.0]},
        ),
    }


def category_pipeline() -> Pipeline:
    """Build the final category classifier with balanced class weights."""
    return make_pipeline(
        LogisticRegression(
            C=2.0,
            class_weight="balanced",
            max_iter=1_000,
            random_state=42,
        )
    )

