"""Named entity extraction through spaCy's pretrained English pipeline."""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def load_ner_pipeline():
    """Load the local spaCy model once; setup instructions are in README.md."""
    import spacy

    try:
        return spacy.load("en_core_web_sm")
    except OSError as error:
        raise RuntimeError(
            "The spaCy English NER model is missing. Run: "
            "python -m spacy download en_core_web_sm"
        ) from error


def extract_entities(text: str) -> list[dict[str, object]]:
    """Return recognized entity text, type, and character offsets."""
    document = load_ner_pipeline()(text)
    return [
        {
            "text": entity.text,
            "label": entity.label_,
            "start": entity.start_char,
            "end": entity.end_char,
        }
        for entity in document.ents
    ]

