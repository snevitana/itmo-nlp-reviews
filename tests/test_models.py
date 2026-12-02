from sklearn.pipeline import Pipeline

from src.models import category_pipeline, sentiment_candidates


def test_sentiment_candidates_include_three_distinct_algorithms():
    candidates = sentiment_candidates()
    assert set(candidates) == {"LogisticRegression", "MultinomialNB", "LinearSVC"}
    assert all(isinstance(pipeline, Pipeline) for pipeline, _ in candidates.values())


def test_category_pipeline_uses_tfidf_and_classifier_steps():
    assert list(category_pipeline().named_steps) == ["tfidf", "classifier"]

