"""Compare sentiment models and uncertainty using validation only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.models import sentiment_candidates
from src.train import load_split, stratified_cap

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
LABELS = ["negative", "neutral", "positive"]
SEED = 42


def paired_stratified_bootstrap(
    y_true: np.ndarray,
    reference: np.ndarray,
    comparison: np.ndarray,
    *,
    repeats: int = 5_000,
) -> dict[str, float | int]:
    """Estimate the paired macro-F1 difference while preserving class counts."""
    rng = np.random.default_rng(SEED)
    label_index = {label: index for index, label in enumerate(LABELS)}
    true_index = np.fromiter((label_index[label] for label in y_true), dtype=int)
    ref_index = np.fromiter((label_index[label] for label in reference), dtype=int)
    comp_index = np.fromiter((label_index[label] for label in comparison), dtype=int)
    ref_confusions = np.zeros((repeats, len(LABELS), len(LABELS)), dtype=np.int64)
    comp_confusions = np.zeros_like(ref_confusions)

    for true_class in range(len(LABELS)):
        rows = np.flatnonzero(true_index == true_class)
        joint_codes = ref_index[rows] * len(LABELS) + comp_index[rows]
        probabilities = np.bincount(
            joint_codes, minlength=len(LABELS) ** 2
        ) / len(rows)
        sampled_joint_counts = rng.multinomial(len(rows), probabilities, size=repeats)
        sampled_joint_counts = sampled_joint_counts.reshape(
            repeats, len(LABELS), len(LABELS)
        )
        ref_confusions[:, true_class, :] = sampled_joint_counts.sum(axis=2)
        comp_confusions[:, true_class, :] = sampled_joint_counts.sum(axis=1)

    def macro_f1(confusions: np.ndarray) -> np.ndarray:
        true_positive = np.diagonal(confusions, axis1=1, axis2=2)
        actual = confusions.sum(axis=2)
        predicted = confusions.sum(axis=1)
        denominator = actual + predicted
        per_class = np.divide(
            2 * true_positive,
            denominator,
            out=np.zeros_like(true_positive, dtype=float),
            where=denominator > 0,
        )
        return per_class.mean(axis=1)

    deltas = macro_f1(comp_confusions) - macro_f1(ref_confusions)

    return {
        "bootstrap_repeats": repeats,
        "delta_macro_f1_observed": float(
            f1_score(y_true, comparison, labels=LABELS, average="macro", zero_division=0)
            - f1_score(y_true, reference, labels=LABELS, average="macro", zero_division=0)
        ),
        "delta_macro_f1_mean": float(deltas.mean()),
        "ci_95_low": float(np.quantile(deltas, 0.025)),
        "ci_95_high": float(np.quantile(deltas, 0.975)),
        "ci_familywise_95_low_two_comparisons": float(np.quantile(deltas, 0.0125)),
        "ci_familywise_95_high_two_comparisons": float(np.quantile(deltas, 0.9875)),
        "share_delta_gt_zero": float(np.mean(deltas > 0)),
    }


def main() -> None:
    train = load_split("train")
    validation = load_split("validation")
    train = stratified_cap(train, "sentiment", 12_000, SEED)
    x_train, y_train = train["review_body"], train["sentiment"]
    x_validation, y_validation = validation["review_body"], validation["sentiment"]
    y_true = y_validation.to_numpy()

    candidates = sentiment_candidates()
    selected = {
        "LogisticRegression-baseline": (candidates["LogisticRegression"][0], 1.0),
        "LinearSVC-tuned": (candidates["LinearSVC"][0], 0.5),
        "MultinomialNB-tuned": (candidates["MultinomialNB"][0], 1.0),
    }
    predictions: dict[str, np.ndarray] = {}
    rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(np.zeros((len(y_train), 1)), y_train)
    predictions["Dummy-majority"] = dummy.predict(np.zeros((len(y_true), 1)))

    for name, (pipeline, parameter) in selected.items():
        parameter_name = "classifier__alpha" if name.startswith("MultinomialNB") else "classifier__C"
        pipeline.set_params(**{parameter_name: parameter})
        pipeline.fit(x_train, y_train)
        predictions[name] = pipeline.predict(x_validation)

    for name, predicted in predictions.items():
        scores = classification_report(
            y_true,
            predicted,
            labels=LABELS,
            output_dict=True,
            zero_division=0,
        )
        rows.append(
            {
                "model": name,
                "validation_macro_f1": float(
                    f1_score(y_true, predicted, labels=LABELS, average="macro")
                ),
                "validation_accuracy": float(accuracy_score(y_true, predicted)),
                "train_rows": int(len(y_train)),
                "validation_rows": int(len(y_true)),
            }
        )
        for label in LABELS:
            class_rows.append(
                {
                    "model": name,
                    "class": label,
                    "precision": scores[label]["precision"],
                    "recall": scores[label]["recall"],
                    "f1": scores[label]["f1-score"],
                    "support": int(scores[label]["support"]),
                }
            )

    agreements: list[dict[str, object]] = []
    model_names = list(predictions)
    for index, left_name in enumerate(model_names):
        for right_name in model_names[index + 1 :]:
            agreements.append(
                {
                    "model_a": left_name,
                    "model_b": right_name,
                    "prediction_agreement": float(
                        np.mean(predictions[left_name] == predictions[right_name])
                    ),
                }
            )

    reference = predictions["LogisticRegression-baseline"]
    bootstrap = {
        name: paired_stratified_bootstrap(y_true, reference, predictions[name])
        for name in ("LinearSVC-tuned", "MultinomialNB-tuned")
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "expanded_validation.csv", index=False)
    pd.DataFrame(class_rows).to_csv(RESULTS_DIR / "validation_class_metrics.csv", index=False)
    pd.DataFrame(agreements).to_csv(
        RESULTS_DIR / "validation_prediction_agreement.csv", index=False
    )
    (RESULTS_DIR / "validation_bootstrap.json").write_text(
        json.dumps(bootstrap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    figure, axis = plt.subplots(figsize=(7, 3.8))
    comparisons = ["LinearSVC-tuned", "MultinomialNB-tuned"]
    for row_index, name in enumerate(comparisons):
        result = bootstrap[name]
        mean = float(result["delta_macro_f1_observed"])
        low = float(result["ci_familywise_95_low_two_comparisons"])
        high = float(result["ci_familywise_95_high_two_comparisons"])
        axis.errorbar(
            mean,
            row_index,
            xerr=[[mean - low], [high - mean]],
            fmt="o",
            capsize=4,
            color="#5576a8",
        )
    axis.axvline(0, color="#c65f5f", linestyle="--", linewidth=1)
    axis.set(
        yticks=range(len(comparisons)),
        yticklabels=["LinearSVC", "MultinomialNB"],
        xlabel="Δ macro-F1 (validation)",
        title="Bootstrap-интервалы Δ macro-F1 vs LR",
    )
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "validation_delta_ci.png", dpi=180)
    plt.close(figure)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nPaired validation bootstrap (comparison minus Logistic Regression):")
    print(json.dumps(bootstrap, ensure_ascii=False, indent=2))
    print("\nPrediction agreement:")
    print(pd.DataFrame(agreements).to_string(index=False))
    print("\nValidation only: the test split was not loaded.")


if __name__ == "__main__":
    main()
