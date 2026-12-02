"""Train, tune, and evaluate the review classifiers."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.models import category_pipeline, sentiment_candidates
from src.preprocessing import prepare_reviews

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "project.json"
RAW_DIR = ROOT / "data" / "raw" / "en"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def load_split(name: str) -> pd.DataFrame:
    path = RAW_DIR / f"{name}.jsonl.gz"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Download the corpus first with: python -m src.download_dataset"
        )
    return prepare_reviews(pd.read_json(path, lines=True, compression="gzip"))


def stratified_cap(frame: pd.DataFrame, label_column: str, max_rows: int, seed: int) -> pd.DataFrame:
    """Sample evenly within labels without changing the source split."""
    groups = frame.groupby(label_column, sort=True, observed=True)
    per_label = max(1, max_rows // groups.ngroups)
    sampled = [
        group.sample(n=min(len(group), per_label), random_state=seed)
        for _, group in groups
    ]
    return pd.concat(sampled, ignore_index=True).sample(frac=1, random_state=seed)


def metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def save_confusion_plot(
    y_true: pd.Series, y_pred: np.ndarray, labels: list[str], output_path: Path, title: str
) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    width = max(8, len(labels) * 0.8)
    height = max(5, len(labels) * 0.6)
    figure, axis = plt.subplots(figsize=(width, height))
    sns.heatmap(
        matrix,
        annot=len(labels) <= 10,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=axis,
    )
    axis.set(title=title, xlabel="Предсказанный класс", ylabel="Истинный класс")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    config = load_config()
    seed = int(config["random_seed"])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading train and validation splits …")
    train_all = load_split("train")
    validation = load_split("validation")
    sentiment_train = stratified_cap(
        train_all, "sentiment", int(config["sentiment_train_max_rows"]), seed
    )
    print(f"Sentiment train rows: {len(sentiment_train):,}; validation rows: {len(validation):,}")

    x_train = sentiment_train["review_body"]
    y_train = sentiment_train["sentiment"]
    x_validation = validation["review_body"]
    y_validation = validation["sentiment"]
    validation_rows: list[dict[str, Any]] = []
    fitted_sentiment: dict[str, Any] = {}
    baseline_metrics: dict[str, float] | None = None

    candidates = sentiment_candidates()
    baseline_pipeline = candidates["LogisticRegression"][0]
    baseline_start = time.perf_counter()
    baseline_pipeline.fit(x_train, y_train)
    baseline_fit_seconds = time.perf_counter() - baseline_start
    baseline_prediction = baseline_pipeline.predict(x_validation)
    baseline_metrics = metrics(y_validation, baseline_prediction)
    validation_rows.append(
        {
            "task": "sentiment",
            "model": "LogisticRegression-baseline",
            "split": "validation",
            **baseline_metrics,
            "fit_seconds": baseline_fit_seconds,
            "best_params": json.dumps({"classifier__C": 1.0}),
        }
    )
    fitted_sentiment["LogisticRegression-baseline"] = baseline_pipeline
    print(f"Baseline F1-macro: {baseline_metrics['f1_macro']:.4f}")

    cross_validation = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
    for model_name, (pipeline, parameter_grid) in candidates.items():
        print(f"Tuning {model_name} …")
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=parameter_grid,
            scoring="f1_macro",
            cv=cross_validation,
            n_jobs=1,
            refit=True,
            return_train_score=False,
        )
        fit_start = time.perf_counter()
        search.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - fit_start
        validation_prediction = search.best_estimator_.predict(x_validation)
        model_metrics = metrics(y_validation, validation_prediction)
        tuned_name = f"{model_name}-tuned"
        validation_rows.append(
            {
                "task": "sentiment",
                "model": tuned_name,
                "split": "validation",
                **model_metrics,
                "fit_seconds": fit_seconds,
                "best_params": json.dumps(search.best_params_, sort_keys=True),
            }
        )
        fitted_sentiment[tuned_name] = search.best_estimator_
        print(
            f"{tuned_name}: F1-macro={model_metrics['f1_macro']:.4f}; "
            f"CV={search.best_score_:.4f}; params={search.best_params_}"
        )

    selected_name = max(
        (row["model"] for row in validation_rows),
        key=lambda name: next(
            row["f1_macro"] for row in validation_rows if row["model"] == name
        ),
    )
    selected_pipeline = fitted_sentiment[selected_name]
    print(f"Selected on validation: {selected_name}")

    category_counts = Counter(train_all["product_category"])
    category_labels = [
        label
        for label, _ in sorted(category_counts.items(), key=lambda item: (-item[1], item[0]))[
            : int(config["category_count"])
        ]
    ]
    category_train = train_all.loc[train_all["product_category"].isin(category_labels)]
    category_samples = [
        group.sample(
            n=min(len(group), int(config["category_train_per_class_max_rows"])),
            random_state=seed,
        )
        for _, group in category_train.groupby("product_category", sort=True, observed=True)
    ]
    category_train = pd.concat(category_samples, ignore_index=True)
    category_validation = validation.loc[validation["product_category"].isin(category_labels)]
    category_model = category_pipeline()
    category_start = time.perf_counter()
    category_model.fit(category_train["review_body"], category_train["product_category"])
    category_fit_seconds = time.perf_counter() - category_start
    category_validation_prediction = category_model.predict(category_validation["review_body"])
    category_validation_metrics = metrics(
        category_validation["product_category"], category_validation_prediction
    )
    validation_rows.append(
        {
            "task": "category",
            "model": "LogisticRegression-balanced",
            "split": "validation",
            **category_validation_metrics,
            "fit_seconds": category_fit_seconds,
            "best_params": json.dumps({"classifier__C": 2.0, "class_weight": "balanced"}),
        }
    )
    joblib.dump(
        {"pipeline": category_model, "labels": category_labels},
        MODEL_DIR / "category.joblib",
    )
    print(
        f"Category classes: {category_labels}; "
        f"validation F1-macro={category_validation_metrics['f1_macro']:.4f}"
    )

    print("Loading test split for the final evaluation …")
    test = load_split("test")
    sentiment_test_prediction = selected_pipeline.predict(test["review_body"])
    sentiment_test_metrics = metrics(test["sentiment"], sentiment_test_prediction)
    test_rows = [
        {
            "task": "sentiment",
            "model": selected_name,
            "split": "test",
            **sentiment_test_metrics,
            "fit_seconds": None,
            "best_params": "final model selected on validation",
        }
    ]
    save_confusion_plot(
        test["sentiment"],
        sentiment_test_prediction,
        ["negative", "neutral", "positive"],
        RESULTS_DIR / "sentiment_confusion_matrix.png",
        "Тональность: итоговая модель на test",
    )
    errors = pd.DataFrame(
        {"actual": test["sentiment"], "predicted": sentiment_test_prediction}
    )
    errors = (
        errors.loc[errors["actual"] != errors["predicted"]]
        .value_counts()
        .rename("count")
        .reset_index()
    )
    errors.to_csv(RESULTS_DIR / "error_analysis.csv", index=False)

    category_test = test.loc[test["product_category"].isin(category_labels)]
    category_test_prediction = category_model.predict(category_test["review_body"])
    category_test_metrics = metrics(
        category_test["product_category"], category_test_prediction
    )
    test_rows.append(
        {
            "task": "category",
            "model": "LogisticRegression-balanced",
            "split": "test",
            **category_test_metrics,
            "fit_seconds": None,
            "best_params": "selected classes and C fixed before test evaluation",
        }
    )
    save_confusion_plot(
        category_test["product_category"],
        category_test_prediction,
        category_labels,
        RESULTS_DIR / "category_confusion_matrix.png",
        "Категория товара: итоговая модель на test",
    )
    joblib.dump(
        {"pipeline": selected_pipeline, "labels": ["negative", "neutral", "positive"]},
        MODEL_DIR / "sentiment.joblib",
    )

    comparison = pd.DataFrame(validation_rows + test_rows)
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    baseline_output = {
        "model": "LogisticRegression",
        "metric": "F1-macro",
        "split": "validation",
        "value": round(baseline_metrics["f1_macro"], 6),
    }
    (RESULTS_DIR / "baseline.json").write_text(
        json.dumps(baseline_output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    figure, axis = plt.subplots(figsize=(8, 4.5))
    train_distribution = sentiment_train["sentiment"].value_counts().reindex(
        ["negative", "neutral", "positive"], fill_value=0
    )
    train_distribution.plot(kind="bar", color=["#c65f5f", "#e5b64f", "#4e9a73"], ax=axis)
    axis.set(title="Тональность в обучающей выборке", xlabel="Класс", ylabel="Число отзывов")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "sentiment_train_distribution.png", dpi=180)
    plt.close(figure)

    output = {
        "dataset": "Amazon Reviews Multi (English)",
        "dataset_revision": "a7b1fa9703f1f930d5c8e1a65c5d2774aaab0c85",
        "seed": seed,
        "sentiment_train_rows": int(len(sentiment_train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "category_labels": category_labels,
        "category_train_rows": int(len(category_train)),
        "category_validation_rows": int(len(category_validation)),
        "category_test_rows": int(len(category_test)),
        "selected_sentiment_model": selected_name,
        "validation_results": validation_rows,
        "test_results": test_rows,
        "test_evaluated_once_after_validation_selection": True,
    }
    (RESULTS_DIR / "evaluation.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("\nFinal test metrics:")
    print(pd.DataFrame(test_rows)[["task", "model", "f1_macro", "accuracy"]].to_string(index=False))
    print(f"\nWrote model and results under {ROOT}")


if __name__ == "__main__":
    main()

