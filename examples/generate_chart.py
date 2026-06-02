#!/usr/bin/env python3
"""
Generate the before/after comparison chart for lencast.

Reads results from docs/results.json (produced by demo.py) and creates
a two-panel figure showing:
  Left:  KV cache utilization across allocation strategies
  Right: Batch throughput with random vs. length-sorted scheduling

Saves to docs/before_after.png.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_results() -> dict:
    path = os.path.join("docs", "results.json")
    if not os.path.exists(path):
        print("No results.json found. Run 'python examples/demo.py' first.")
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


def build_chart(results: dict, output_path: str = "docs/before_after.png"):
    alloc = results["allocation"]
    batch = results["batching"]
    cost = results["cost"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.patch.set_facecolor("white")

    # Color palette
    baseline_color = "#b0b0b0"
    lencast_color = "#2e86de"
    sorted_color = "#2e86de"
    random_color = "#b0b0b0"

    # --- Panel 1: KV Cache Utilization ---
    ax1 = axes[0]
    labels = ["Fixed\n4096", "Fixed\n2048", "Fixed\n1024", "Fixed\n512", "lencast"]
    utils = [
        alloc["fixed_4096"]["utilization"] * 100,
        alloc["fixed_2048"]["utilization"] * 100,
        alloc["fixed_1024"]["utilization"] * 100,
        alloc["fixed_512"]["utilization"] * 100,
        alloc["lencast"]["utilization"] * 100,
    ]
    colors = [baseline_color, baseline_color, baseline_color, baseline_color, lencast_color]
    bars1 = ax1.bar(labels, utils, color=colors, edgecolor="white", linewidth=0.5)
    ax1.set_ylabel("KV Cache Utilization (%)", fontsize=11)
    ax1.set_title("Allocation Efficiency", fontsize=13, fontweight="bold", pad=12)
    ax1.set_ylim(0, 100)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for bar, val in zip(bars1, utils):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    # --- Panel 2: Batch Throughput ---
    ax2 = axes[1]
    thr_labels = ["Random\nBatching", "Length-Sorted\n(lencast)"]
    thr_vals = [batch["random"]["throughput"], batch["length_sorted"]["throughput"]]
    thr_colors = [random_color, sorted_color]
    bars2 = ax2.bar(thr_labels, thr_vals, color=thr_colors, edgecolor="white", linewidth=0.5, width=0.5)
    ax2.set_ylabel("Throughput (requests / latency unit)", fontsize=11)
    ax2.set_title("Batch Scheduling", fontsize=13, fontweight="bold", pad=12)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, val in zip(bars2, thr_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    speedup = batch["speedup"]
    ax2.annotate(
        f"{speedup:.2f}x faster",
        xy=(1, thr_vals[1]),
        xytext=(1.25, thr_vals[1] * 0.7),
        fontsize=10,
        fontweight="bold",
        color=sorted_color,
        arrowprops=dict(arrowstyle="->", color=sorted_color, lw=1.5),
    )

    # --- Panel 3: Cost Savings ---
    ax3 = axes[2]
    cost_labels = ["Fixed\n(max=4096)", "lencast"]
    cost_vals = [cost["fixed_cost"], cost["predicted_cost"]]
    cost_colors = [random_color, lencast_color]
    bars3 = ax3.bar(cost_labels, cost_vals, color=cost_colors, edgecolor="white", linewidth=0.5, width=0.5)
    ax3.set_ylabel("KV Cache Cost ($)", fontsize=11)
    ax3.set_title("Serving Cost (per 1K requests)", fontsize=13, fontweight="bold", pad=12)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    for bar, val in zip(bars3, cost_vals):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.1,
            f"${val:.2f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    savings_pct = cost["savings_pct"]
    ax3.annotate(
        f"{savings_pct:.0f}% saved",
        xy=(1, cost_vals[1]),
        xytext=(1.3, cost_vals[0] * 0.6),
        fontsize=10,
        fontweight="bold",
        color=lencast_color,
        arrowprops=dict(arrowstyle="->", color=lencast_color, lw=1.5),
    )

    fig.suptitle(
        "lencast: Before vs. After",
        fontsize=15,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Chart saved to {output_path}")
    plt.close(fig)


def main():
    results = load_results()
    build_chart(results)


if __name__ == "__main__":
    main()
