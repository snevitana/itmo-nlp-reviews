import numpy as np

from src.validation_analysis import paired_stratified_bootstrap


def test_paired_bootstrap_is_zero_for_identical_predictions():
    truth = np.array(["negative", "negative", "neutral", "neutral", "positive", "positive"])
    predicted = np.array(["negative", "neutral", "neutral", "positive", "positive", "positive"])

    result = paired_stratified_bootstrap(truth, predicted, predicted, repeats=100)

    assert result["delta_macro_f1_mean"] == 0.0
    assert result["ci_95_low"] == 0.0
    assert result["ci_95_high"] == 0.0
