import pandas as pd
import pytest

from src.preprocessing import clean_text, prepare_reviews, sentiment_from_stars


@pytest.mark.parametrize(
    ("stars", "expected"),
    [(1, "negative"), (2, "negative"), (3, "neutral"), (4, "positive"), (5, "positive")],
)
def test_sentiment_from_stars_maps_all_rating_bands(stars, expected):
    assert sentiment_from_stars(stars) == expected


def test_clean_text_unescapes_html_and_keeps_negation():
    assert clean_text("<b>Not</b>&nbsp; good!") == "Not good!"


def test_prepare_reviews_drops_empty_duplicate_and_invalid_rating_rows():
    source = pd.DataFrame(
        [
            {"review_id": "r1", "review_body": "Good", "stars": 5, "product_category": "Books"},
            {"review_id": "r1", "review_body": "Duplicate", "stars": 1, "product_category": "Books"},
            {"review_id": "r2", "review_body": "  ", "stars": 4, "product_category": "Books"},
            {"review_id": "r3", "review_body": "Unknown", "stars": 9, "product_category": "Books"},
        ]
    )
    prepared = prepare_reviews(source)
    assert prepared[["review_id", "sentiment", "product_category"]].to_dict("records") == [
        {"review_id": "r1", "sentiment": "positive", "product_category": "books"}
    ]


def test_prepare_reviews_rejects_missing_required_columns():
    with pytest.raises(ValueError, match="required columns"):
        prepare_reviews(pd.DataFrame({"review_body": ["text"]}))

