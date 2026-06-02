"""Tests for optimizer utilities."""

import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lencast.optimizer import (
    evaluate_fixed_allocation,
    evaluate_predicted_allocation,
    simulate_batching,
    compute_cost_savings,
)


def test_fixed_allocation_no_truncation():
    actual = np.array([100, 200, 300])
    result = evaluate_fixed_allocation(actual, max_tokens=4096)
    assert result.truncation_count == 0
    assert result.truncation_rate == 0.0
    assert result.total_allocated == 4096 * 3
    assert result.total_actual == 600


def test_fixed_allocation_with_truncation():
    actual = np.array([100, 200, 5000])
    result = evaluate_fixed_allocation(actual, max_tokens=4096)
    assert result.truncation_count == 1
    assert result.total_actual == 100 + 200 + 4096


def test_predicted_allocation():
    actual = np.array([100, 200, 300])
    predicted = np.array([120, 250, 350])
    result = evaluate_predicted_allocation(actual, predicted)
    assert result.truncation_count == 0
    assert result.total_allocated == 720
    assert result.total_wasted == 720 - 600


def test_batching_sorted_vs_random():
    rng = np.random.RandomState(42)
    lengths = np.concatenate([rng.randint(10, 50, 50), rng.randint(200, 500, 50)])
    random_result = simulate_batching(lengths, batch_size=16, sort_by_length=False)
    sorted_result = simulate_batching(lengths, batch_size=16, sort_by_length=True)
    # Sorted should have better utilization
    assert sorted_result.avg_batch_utilization > random_result.avg_batch_utilization


def test_cost_savings():
    actual = np.array([100, 200, 300])
    predicted = np.array([120, 250, 350])
    cost = compute_cost_savings(actual, 4096, predicted)
    assert cost["savings"] > 0
    assert cost["savings_pct"] > 0


if __name__ == "__main__":
    test_fixed_allocation_no_truncation()
    test_fixed_allocation_with_truncation()
    test_predicted_allocation()
    test_batching_sorted_vs_random()
    test_cost_savings()
    print("All optimizer tests passed.")
