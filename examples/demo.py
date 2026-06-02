#!/usr/bin/env python3
"""
End-to-end lencast demo.

Generates a synthetic dataset, trains the length predictor, evaluates
prediction quality, and computes optimization metrics comparing lencast
against fixed max_tokens baselines.

Run from the repo root:
    python examples/demo.py
"""

import os
import sys
import json
import time

import numpy as np

# Allow imports when running from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.generate_dataset import generate_dataset
from lencast.features import FeatureExtractor
from lencast.predictor import LengthPredictor
from lencast.optimizer import (
    evaluate_fixed_allocation,
    evaluate_predicted_allocation,
    simulate_batching,
    compute_cost_savings,
)


def main():
    print("=" * 64)
    print("lencast: Output Length Forecasting Demo")
    print("=" * 64)

    # 1. Generate dataset
    print("\n[1/5] Generating dataset...")
    t0 = time.time()
    samples = generate_dataset(n=5000, seed=42)
    print(f"  Generated {len(samples)} samples in {time.time()-t0:.2f}s")

    # 2. Extract features
    print("\n[2/5] Extracting features...")
    t0 = time.time()
    extractor = FeatureExtractor()
    prompts = [s["prompt"] for s in samples]
    lengths = np.array([s["output_tokens"] for s in samples], dtype=float)

    features_list = extractor.extract_batch(prompts)
    X = np.array([f.to_vector() for f in features_list])
    print(f"  Extracted {X.shape[1]} features from {X.shape[0]} prompts in {time.time()-t0:.2f}s")

    # 3. Train/test split and model training
    print("\n[3/5] Training predictor...")
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = lengths[:split], lengths[split:]

    t0 = time.time()
    predictor = LengthPredictor(safety_percentile=90.0)
    predictor.fit(X_train, y_train)
    train_time = time.time() - t0
    print(f"  Trained in {train_time:.2f}s")

    # 4. Evaluate prediction accuracy
    print("\n[4/5] Evaluating prediction accuracy...")
    metrics = predictor.evaluate(X_test, y_test)
    print(f"  MAE:  {metrics['mae']:.1f} tokens")
    print(f"  MAPE: {metrics['mape']:.1f}%")
    print(f"  RMSE: {metrics['rmse']:.1f} tokens")
    print(f"  R2:   {metrics['r2']:.3f}")
    print(f"  Truncation rate at optimal max_tokens: {metrics['truncation_rate_at_optimal']:.1%}")

    # Feature importances
    importances = predictor.feature_importances()
    names = features_list[0].feature_names()
    ranked = sorted(zip(names, importances), key=lambda x: -x[1])
    print("\n  Top 5 features:")
    for name, imp in ranked[:5]:
        print(f"    {name:35s} {imp:.4f}")

    # 5. Optimization comparison
    print("\n[5/5] Optimization comparison...")
    opt_max = predictor.optimal_max_tokens(X_test)

    print("\n  --- KV Cache Allocation ---")
    for fixed_val in [4096, 2048, 1024, 512]:
        result = evaluate_fixed_allocation(y_test, fixed_val)
        print(
            f"  Fixed {fixed_val:>5d}: "
            f"utilization={result.utilization:.1%}, "
            f"waste={result.total_wasted:>10,} tokens, "
            f"truncation={result.truncation_rate:.1%}"
        )

    pred_result = evaluate_predicted_allocation(y_test, opt_max)
    print(
        f"  lencast:      "
        f"utilization={pred_result.utilization:.1%}, "
        f"waste={pred_result.total_wasted:>10,} tokens, "
        f"truncation={pred_result.truncation_rate:.1%}"
    )

    # Cost savings
    cost = compute_cost_savings(y_test, 4096, opt_max)
    print(f"\n  Estimated cost savings vs fixed-4096 (per {len(y_test)} requests):")
    print(f"    Fixed cost:     ${cost['fixed_cost']:.2f}")
    print(f"    Predicted cost: ${cost['predicted_cost']:.2f}")
    print(f"    Savings:        ${cost['savings']:.2f} ({cost['savings_pct']:.1f}%)")

    # Batch scheduling comparison
    print("\n  --- Batch Scheduling (batch_size=32) ---")
    random_batch = simulate_batching(y_test, batch_size=32, sort_by_length=False)
    sorted_batch = simulate_batching(y_test, batch_size=32, sort_by_length=True)
    print(
        f"  Random order:  throughput={random_batch.throughput:.2f} req/unit, "
        f"utilization={random_batch.avg_batch_utilization:.1%}"
    )
    print(
        f"  Length-sorted:  throughput={sorted_batch.throughput:.2f} req/unit, "
        f"utilization={sorted_batch.avg_batch_utilization:.1%}"
    )
    speedup = sorted_batch.throughput / max(random_batch.throughput, 1e-12)
    print(f"  Throughput gain: {speedup:.2f}x")

    # Save metrics for chart generation
    results = {
        "prediction": metrics,
        "allocation": {
            "fixed_4096": {
                "utilization": evaluate_fixed_allocation(y_test, 4096).utilization,
                "waste": evaluate_fixed_allocation(y_test, 4096).total_wasted,
                "truncation": evaluate_fixed_allocation(y_test, 4096).truncation_rate,
            },
            "fixed_2048": {
                "utilization": evaluate_fixed_allocation(y_test, 2048).utilization,
                "waste": evaluate_fixed_allocation(y_test, 2048).total_wasted,
                "truncation": evaluate_fixed_allocation(y_test, 2048).truncation_rate,
            },
            "fixed_1024": {
                "utilization": evaluate_fixed_allocation(y_test, 1024).utilization,
                "waste": evaluate_fixed_allocation(y_test, 1024).total_wasted,
                "truncation": evaluate_fixed_allocation(y_test, 1024).truncation_rate,
            },
            "fixed_512": {
                "utilization": evaluate_fixed_allocation(y_test, 512).utilization,
                "waste": evaluate_fixed_allocation(y_test, 512).total_wasted,
                "truncation": evaluate_fixed_allocation(y_test, 512).truncation_rate,
            },
            "lencast": {
                "utilization": pred_result.utilization,
                "waste": pred_result.total_wasted,
                "truncation": pred_result.truncation_rate,
            },
        },
        "batching": {
            "random": {
                "throughput": random_batch.throughput,
                "utilization": random_batch.avg_batch_utilization,
            },
            "length_sorted": {
                "throughput": sorted_batch.throughput,
                "utilization": sorted_batch.avg_batch_utilization,
            },
            "speedup": speedup,
        },
        "cost": cost,
    }
    os.makedirs("docs", exist_ok=True)
    with open("docs/results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to docs/results.json")

    print("\n" + "=" * 64)
    print("Done. Run 'python examples/generate_chart.py' to create the comparison chart.")
    print("=" * 64)

    return results


if __name__ == "__main__":
    main()
