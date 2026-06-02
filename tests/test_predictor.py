"""Tests for the length predictor."""

import sys
import os
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lencast.predictor import LengthPredictor


def _make_data(n=500, seed=123):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, 5)
    # Output length is a noisy linear function of features
    y = 100 + 30 * X[:, 0] + 20 * X[:, 1] - 10 * X[:, 2] + rng.randn(n) * 15
    y = np.maximum(y, 1)
    return X, y


def test_fit_predict():
    X, y = _make_data()
    pred = LengthPredictor(safety_percentile=90.0, n_estimators=50, max_depth=3)
    pred.fit(X, y)
    results = pred.predict(X[:5])
    assert len(results) == 5
    for r in results:
        assert r.predicted_tokens >= 1
        assert r.lower_bound <= r.predicted_tokens <= r.upper_bound


def test_evaluate():
    X, y = _make_data()
    pred = LengthPredictor(n_estimators=50, max_depth=3)
    pred.fit(X[:400], y[:400])
    metrics = pred.evaluate(X[400:], y[400:])
    assert "mae" in metrics
    assert "r2" in metrics
    assert metrics["r2"] > 0.5  # should learn the linear pattern


def test_optimal_max_tokens():
    X, y = _make_data()
    pred = LengthPredictor(safety_percentile=90.0, n_estimators=50, max_depth=3)
    pred.fit(X, y)
    opt = pred.optimal_max_tokens(X[:10])
    assert len(opt) == 10
    assert all(o >= 1 for o in opt)


def test_save_load():
    X, y = _make_data()
    pred = LengthPredictor(n_estimators=50, max_depth=3)
    pred.fit(X, y)
    before = pred.predict_mean(X[:5])

    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
        path = f.name
    try:
        pred.save(path)
        loaded = LengthPredictor.load(path)
        after = loaded.predict_mean(X[:5])
        np.testing.assert_array_equal(before, after)
    finally:
        os.unlink(path)


def test_not_fitted_raises():
    pred = LengthPredictor()
    try:
        pred.predict(np.zeros((1, 5)))
        assert False, "Should have raised RuntimeError"
    except RuntimeError:
        pass


if __name__ == "__main__":
    test_fit_predict()
    test_evaluate()
    test_optimal_max_tokens()
    test_save_load()
    test_not_fitted_raises()
    print("All predictor tests passed.")
