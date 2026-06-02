"""lencast: Predictive output length forecasting for LLM API optimization."""

__version__ = "0.1.0"

from lencast.features import FeatureExtractor, PromptFeatures
from lencast.predictor import LengthPredictor, PredictionResult
from lencast.optimizer import (
    evaluate_fixed_allocation,
    evaluate_predicted_allocation,
    simulate_batching,
)

__all__ = [
    "FeatureExtractor",
    "PromptFeatures",
    "LengthPredictor",
    "PredictionResult",
    "evaluate_fixed_allocation",
    "evaluate_predicted_allocation",
    "simulate_batching",
]
