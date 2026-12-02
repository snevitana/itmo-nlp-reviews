"""Create comparison charts from saved metrics without re-evaluating the test set."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def main() -> None:
    results = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    validation = results.loc[
        (results["task"] == "sentiment") & (results["split"] == "validation")
    ].copy()
    labels = {
        "LogisticRegression-baseline": "LR baseline",
        "LogisticRegression-tuned": "LR tuned",
        "MultinomialNB-tuned": "Multinomial NB",
        "LinearSVC-tuned": "LinearSVC",
    }
    validation["display_name"] = validation["model"].map(labels)
    validation = validation.sort_values("f1_macro", ascending=True)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    bars = axis.barh(validation["display_name"], validation["f1_macro"], color="#5576a8")
    axis.set(
        title="Сравнение моделей тональности на validation",
        xlabel="F1-macro",
        xlim=(0, max(0.75, validation["f1_macro"].max() + 0.08)),
    )
    axis.grid(axis="x", alpha=0.25)
    for bar, value in zip(bars, validation["f1_macro"], strict=True):
        axis.text(value + 0.004, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "sentiment_model_comparison.png", dpi=180)
    plt.close(figure)

    category = results.loc[
        (results["task"] == "category") & (results["split"] == "validation")
    ]
    figure, axis = plt.subplots(figsize=(6, 3.8))
    value = float(category.iloc[0]["f1_macro"])
    axis.barh(["8 категорий"], [value], color="#a174a8")
    axis.set(title="Категории товаров на validation", xlabel="F1-macro", xlim=(0, 0.75))
    axis.text(value + 0.01, 0, f"{value:.3f}", va="center")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "category_validation_f1.png", dpi=180)
    plt.close(figure)
    print("Wrote validation-only comparison charts. No test predictions were recomputed.")


if __name__ == "__main__":
    main()

