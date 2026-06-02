"""Optimization utilities for max_tokens allocation and batch scheduling."""

from dataclasses import dataclass

import numpy as np


@dataclass
class AllocationResult:
    """Metrics for a max_tokens allocation strategy."""

    total_allocated: int
    total_actual: int
    total_wasted: int
    utilization: float
    truncation_count: int
    truncation_rate: float
    requests: int


@dataclass
class BatchResult:
    """Metrics for a batch scheduling strategy."""

    total_batches: int
    total_latency_units: float
    avg_batch_utilization: float
    throughput: float


def evaluate_fixed_allocation(
    actual_lengths: np.ndarray, max_tokens: int
) -> AllocationResult:
    """
    Evaluate a fixed max_tokens allocation. Every request gets the same
    ceiling, regardless of how many tokens it actually needs.
    """
    n = len(actual_lengths)
    allocated = np.full(n, max_tokens)
    truncated = actual_lengths > max_tokens
    effective = np.minimum(actual_lengths, max_tokens)
    total_alloc = int(np.sum(allocated))
    total_eff = int(np.sum(effective))
    return AllocationResult(
        total_allocated=total_alloc,
        total_actual=total_eff,
        total_wasted=total_alloc - total_eff,
        utilization=total_eff / max(total_alloc, 1),
        truncation_count=int(np.sum(truncated)),
        truncation_rate=float(np.mean(truncated)),
        requests=n,
    )


def evaluate_predicted_allocation(
    actual_lengths: np.ndarray,
    predicted_max_tokens: np.ndarray,
) -> AllocationResult:
    """
    Evaluate a per-request max_tokens allocation produced by the predictor.
    """
    truncated = actual_lengths > predicted_max_tokens
    effective = np.minimum(actual_lengths, predicted_max_tokens)
    total_alloc = int(np.sum(predicted_max_tokens))
    total_eff = int(np.sum(effective))
    return AllocationResult(
        total_allocated=total_alloc,
        total_actual=total_eff,
        total_wasted=total_alloc - total_eff,
        utilization=total_eff / max(total_alloc, 1),
        truncation_count=int(np.sum(truncated)),
        truncation_rate=float(np.mean(truncated)),
        requests=len(actual_lengths),
    )


def simulate_batching(
    output_lengths: np.ndarray,
    batch_size: int,
    sort_by_length: bool = False,
) -> BatchResult:
    """
    Simulate batch processing of LLM requests.

    Within a batch, all requests execute in parallel. The batch finishes when
    the longest response completes. Shorter responses sit idle for the
    remainder, wasting GPU cycles proportional to (batch_max - their_length).

    Sorting by predicted output length groups similar-length requests, cutting
    idle waste and raising effective throughput.
    """
    n = len(output_lengths)
    lengths = output_lengths.copy()
    if sort_by_length:
        lengths = np.sort(lengths)

    total_latency = 0.0
    utilization_sum = 0.0
    num_batches = 0

    for start in range(0, n, batch_size):
        batch = lengths[start : start + batch_size]
        batch_max = float(np.max(batch))
        batch_sum = float(np.sum(batch))
        capacity = batch_max * len(batch)
        total_latency += batch_max
        utilization_sum += batch_sum / max(capacity, 1.0)
        num_batches += 1

    return BatchResult(
        total_batches=num_batches,
        total_latency_units=total_latency,
        avg_batch_utilization=utilization_sum / max(num_batches, 1),
        throughput=n / max(total_latency, 1.0),
    )


def compute_cost_savings(
    actual_lengths: np.ndarray,
    fixed_max: int,
    predicted_max: np.ndarray,
    price_per_1k_allocated: float = 0.03,
) -> dict:
    """
    Estimate dollar savings from predicted allocation on self-hosted serving
    where KV cache memory is pre-allocated per request based on max_tokens.

    price_per_1k_allocated approximates the amortized GPU cost of reserving
    1,000 token slots of KV cache memory for one request.
    """
    n = len(actual_lengths)
    fixed_cost = (fixed_max * n / 1000.0) * price_per_1k_allocated
    predicted_cost = (float(np.sum(predicted_max)) / 1000.0) * price_per_1k_allocated
    return {
        "fixed_cost": round(fixed_cost, 4),
        "predicted_cost": round(predicted_cost, 4),
        "savings": round(fixed_cost - predicted_cost, 4),
        "savings_pct": round((1.0 - predicted_cost / max(fixed_cost, 1e-12)) * 100, 2),
    }
