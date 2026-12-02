"""Lightweight extractive summary using sentence TF-IDF centrality."""

from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def summarize(text: str, max_sentences: int = 2) -> str:
    """Select central sentences in their original order."""
    if max_sentences < 1:
        raise ValueError("max_sentences must be at least one")
    sentences = [sentence.strip() for sentence in SENTENCE_RE.split(text.strip())]
    sentences = [sentence for sentence in sentences if sentence]
    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    matrix = TfidfVectorizer(ngram_range=(1, 2), stop_words="english").fit_transform(
        sentences
    )
    similarity = cosine_similarity(matrix)
    centrality = similarity.sum(axis=1) - 1.0
    chosen = np.argsort(-centrality)[:max_sentences]
    return " ".join(sentences[index] for index in sorted(chosen))

