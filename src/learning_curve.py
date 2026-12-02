"""Plot the baseline learning curve using train and validation only."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

from src.models import sentiment_candidates
from src.train import load_split, stratified_cap

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def main() -> None:
    train_all = load_split("train")
    validation = load_split("validation")
    seed = 42
    train_cap = stratified_cap(train_all, "sentiment", 12_000, seed)
    sizes = [3_000, 6_000, 9_000, 12_000]
    pipeline = sentiment_candidates()["LogisticRegression"][0]
    curve: list[dict[str, float | int]] = []

    for size in sizes:
        subset = stratified_cap(train_cap, "sentiment", size, seed)
        pipeline.fit(subset["review_body"], subset["sentiment"])
        train_prediction = pipeline.predict(subset["review_body"])
        validation_prediction = pipeline.predict(validation["review_body"])
        curve.append(
            {
                "train_rows": int(len(subset)),
                "train_f1_macro": float(
                    f1_score(subset["sentiment"], train_prediction, average="macro")
                ),
                "validation_f1_macro": float(
                    f1_score(validation["sentiment"], validation_prediction, average="macro")
                ),
            }
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "sentiment_learning_curve.json").write_text(
        json.dumps(curve, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    figure, axis = plt.subplots(figsize=(7, 4.2))
    axis.plot(
        [row["train_rows"] for row in curve],
        [row["train_f1_macro"] for row in curve],
        marker="o",
        label="Train",
    )
    axis.plot(
        [row["train_rows"] for row in curve],
        [row["validation_f1_macro"] for row in curve],
        marker="o",
        label="Validation",
    )
    axis.set(
        title="Кривая обучения baseline Logistic Regression",
        xlabel="Число обучающих отзывов",
        ylabel="F1-macro",
        ylim=(0.45, 1.0),
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "sentiment_learning_curve.png", dpi=180)
    plt.close(figure)
    print("Wrote train/validation learning curve. The test split was not loaded.")


if __name__ == "__main__":
    main()
