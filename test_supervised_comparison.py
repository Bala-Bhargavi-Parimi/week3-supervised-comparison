import numpy as np
import pytest
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from supervised_comparison import (
    evaluate_classifiers,
    evaluate_regressors,
    make_synthetic_regression_data,
)


def test_regression_poly_beats_dummy_on_validation():
    x, y = make_synthetic_regression_data(n_samples=60, seed=42)
    x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.3, random_state=42)
    results = evaluate_regressors(x_train, y_train, x_val, y_val)

    assert set(results.keys()) == {"DummyRegressor", "LinearRegression", "Poly2_Linear"}
    assert results["Poly2_Linear"]["mse"] < results["DummyRegressor"]["mse"]
    assert results["Poly2_Linear"]["r2"] > 0.8


def test_regression_rejects_too_few_samples():
    with pytest.raises(ValueError):
        make_synthetic_regression_data(n_samples=3, seed=42)


def test_classifiers_return_valid_accuracies_on_wine():
    wine = load_wine()
    x_train, x_val, y_train, y_val = train_test_split(
        wine.data, wine.target, test_size=0.25, stratify=wine.target, random_state=42
    )
    scores, pipes = evaluate_classifiers(x_train, y_train, x_val, y_val)

    assert set(scores.keys()) == {"LogisticRegression", "KNN", "SVC"}
    assert set(pipes.keys()) == {"LogisticRegression", "KNN", "SVC"}
    for acc in scores.values():
        assert 0.0 <= acc <= 1.0


def test_negative_and_duplicate_inputs_do_not_crash():
    x = np.array([[-2.0], [-2.0], [-1.0], [0.0], [1.0], [2.0], [2.0], [3.0]])
    y = np.array([1.0, 1.0, 0.5, 0.0, 0.5, 1.0, 1.0, 2.5])
    results = evaluate_regressors(x[:5], y[:5], x[5:], y[5:])
    assert np.isfinite(results["Poly2_Linear"]["mse"])