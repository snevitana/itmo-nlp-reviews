import pytest

from src.summarization import summarize


def test_summarize_returns_all_sentences_when_within_limit():
    text = "Good battery. It lasts all day."
    assert summarize(text, max_sentences=2) == text


def test_summarize_selects_representative_sentences_in_original_order():
    text = (
        "The battery is excellent and lasts all day. "
        "The color is blue. "
        "Battery life is excellent for travel."
    )
    summary = summarize(text, max_sentences=2)
    assert "battery is excellent" in summary.lower()
    assert "color is blue" not in summary.lower()
    assert summary.lower().index("battery is excellent") < summary.lower().index("battery life")


def test_summarize_rejects_zero_sentence_limit():
    with pytest.raises(ValueError, match="at least one"):
        summarize("Example sentence.", max_sentences=0)

