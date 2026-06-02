"""Output length prediction using quantile-aware gradient boosted trees."""

import pickle
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


@dataclass
class PredictionResult:
    """Single prediction with confidence interval."""

    predicted_tokens: int
    lower_bound: int
    upper_bound: int


class LengthPredictor:
    """
    Predicts LLM output token count from prompt features.

    Uses three gradient boosted tree models:
      - A mean regressor for point estimates
      - An upper quantile regressor for safe max_tokens allocation
      - A lower quantile regressor for confidence intervals

    The safety_percentile controls how conservative the max_tokens allocation
    is. At 90%, roughly 90% of actual outputs will fit within the predicted
    max_tokens, balancing waste against truncation.
    """

    def __init__(
        self,
        safety_percentile: float = 90.0,
        n_estimators: int = 200,
        max_depth: int = 5,
        learning_rate: float = 0.1,
    ):
        self.safety_percentile = safety_percentile
        self._params = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=42,
        )
        self.model = GradientBoostingRegressor(loss="squared_error", **self._params)
        self.upper_model = GradientBoostingRegressor(
            loss="quantile", alpha=safety_percentile / 100.0, **self._params
        )
        self.lower_model = GradientBoostingRegressor(
            loss="quantile", alpha=1.0 - safety_percentile / 100.0, **self._params
        )
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LengthPredictor":
        self.model.fit(X, y)
        self.upper_model.fit(X, y)
        self.lower_model.fit(X, y)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> List[PredictionResult]:
        self._check_fitted()
        means = self.model.predict(X)
        uppers = self.upper_model.predict(X)
        lowers = self.lower_model.predict(X)
        results = []
        for m, lo, hi in zip(means, lowers, uppers):
            results.append(
                PredictionResult(
                    predicted_tokens=max(1, int(round(m))),
                    lower_bound=max(1, int(round(lo))),
                    upper_bound=max(1, int(round(hi))),
                )
            )
        return results

    def predict_mean(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return np.maximum(1, np.round(self.model.predict(X))).astype(int)

    def optimal_max_tokens(self, X: np.ndarray, margin: int = 32) -> np.ndarray:
        """
        Compute optimal max_tokens using upper quantile prediction plus a
        small fixed margin. This allocation keeps truncation rare while
        dramatically reducing KV cache waste compared to a fixed ceiling.
        """
        self._check_fitted()
        upper = self.upper_model.predict(X)
        return np.maximum(1, np.round(upper).astype(int) + margin)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        self._check_fitted()
        pred = self.model.predict(X)
        residuals = pred - y
        abs_err = np.abs(residuals)
        mae = float(np.mean(abs_err))
        mape = float(np.mean(abs_err / np.maximum(y, 1)) * 100)
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))

        # Truncation rate at optimal max_tokens
        opt = self.optimal_max_tokens(X)
        truncation_rate = float(np.mean(y > opt))

        return {
            "mae": mae,
            "mape": mape,
            "rmse": rmse,
            "r2": r2,
            "truncation_rate_at_optimal": truncation_rate,
        }

    def feature_importances(self) -> np.ndarray:
        self._check_fitted()
        return self.model.feature_importances_

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "model": self.model,
                    "upper_model": self.upper_model,
                    "lower_model": self.lower_model,
                    "safety_percentile": self.safety_percentile,
                },
                f,
            )

    @classmethod
    def load(cls, path: str) -> "LengthPredictor":
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls(safety_percentile=data["safety_percentile"])
        obj.model = data["model"]
        obj.upper_model = data["upper_model"]
        obj.lower_model = data["lower_model"]
        obj._fitted = True
        return obj

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
