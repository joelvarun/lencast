# lencast

Predictive output length forecasting for LLM API cost and latency optimization.

## Problem

Every LLM API call requires a `max_tokens` parameter. Set it too high and you waste KV cache memory on the serving side, reducing the number of concurrent requests the GPU can handle. Set it too low and outputs get truncated, forcing expensive retries. Most applications default to a fixed ceiling (commonly 4096), which means 95% of the allocated KV cache sits unused for a typical query mix.

On the batch scheduling side, serving engines like vLLM process requests in batches. A batch finishes when its longest response completes, so mixing a 30-token answer with a 900-token explanation wastes cycles while the short request sits idle.

Both problems have the same root cause: you do not know how long the output will be before you generate it.

## What It Does

lencast predicts how many tokens an LLM will produce for a given prompt, before the request is sent. It uses lightweight feature extraction (18 prompt-derived signals) and quantile gradient boosted trees to produce both a point estimate and a confidence interval. These predictions feed two optimizers:

1. **max_tokens Optimizer**: Sets a per-request token ceiling using the upper quantile prediction plus a small safety margin. This keeps KV cache allocation tight while keeping truncation below 5%.

2. **Batch Scheduler**: Groups requests by predicted output length so that requests within each batch finish at roughly the same time, eliminating idle GPU cycles.

The predictor trains on historical (prompt, actual_output_length) pairs and requires no access to model internals.

## Why It Is Interesting

Output length prediction for LLM serving optimization was formalized as a research problem at ICLR 2026 (arXiv:2602.11812). lencast takes this idea and builds a production-ready tool around it, with two contributions beyond the paper:

- **Quantile regression for safety-aware allocation**: Instead of a single point prediction, lencast fits upper and lower quantile models. The upper quantile directly becomes the max_tokens ceiling, giving explicit control over the truncation/waste tradeoff.

- **Length-aware batch scheduling**: Sorting requests by predicted length before batching is a simple operation that yields large throughput gains (3x in our benchmarks), yet is absent from most serving pipelines.

The feature set is deliberately cheap to compute (regex pattern matching, token counts, keyword detection) so that prediction overhead is negligible compared to the LLM inference it optimizes.

## Architecture

System flow showing the inference and training paths through lencast:

[View on FigJam](https://www.figma.com/board/kxyxeX0ub7JQG01XG2y8TO)

The diagram shows prompts flowing through the Feature Extractor and Quantile GBT Predictor, then splitting into the max_tokens Optimizer and Batch Scheduler paths before reaching the LLM serving engine.

```mermaid
graph LR
    A[Incoming Prompts] --> B[Feature Extractor]
    B -->|18-dim vector| C[Quantile GBT Predictor]
    C --> D[Predicted Length]
    D --> E[max_tokens Optimizer]
    D --> F[Batch Scheduler]
    E -->|tight ceiling| G[LLM Serving Engine]
    F -->|sorted batches| G
    G --> H[Responses]
    I[Training Data] --> J[GBT Training]
    J -.->|fitted model| C
```

## Results

![Before vs After](docs/before_after.png)

**What the chart measures**: KV cache utilization (actual output tokens divided by allocated max_tokens, averaged across all requests), batch throughput (requests processed per unit of latency), and estimated serving cost for 1,000 requests based on KV cache allocation at $0.03 per 1K token-slots.

**Baseline**: Fixed max_tokens=4096 for all requests (the common default). Random request ordering for batching.

**What changed**: lencast predicts per-request output length using 18 prompt features and a gradient boosted tree ensemble, then sets max_tokens to the 90th percentile prediction plus a 32-token margin.

**Results on held-out test set (1,000 requests)**:

| Metric | Fixed (4096) | lencast | Change |
|---|---|---|---|
| KV cache utilization | 4.9% | 55.1% | 11.2x higher |
| Token waste | 3,895,606 | 159,942 | 95.9% reduction |
| Truncation rate | 0.0% | 4.4% | Controlled tradeoff |
| Batch throughput | 0.04 req/unit | 0.13 req/unit | 3.12x faster |
| Serving cost (1K req) | $122.88 | $10.69 | 91.3% savings |

The predictor achieves R2=0.718 with MAE of 69.3 tokens on the test set. The top predictive features are word count, max line length, unique word ratio, and character count.

## How to Run

**Requirements**: Python 3.9+

```bash
# Clone and install
git clone https://github.com/joelvarun/lencast.git
cd lencast
pip install -r requirements.txt

# Run the full demo (generates dataset, trains model, evaluates, saves results)
python examples/demo.py

# Generate the comparison chart from saved results
python examples/generate_chart.py

# Run tests
python tests/test_features.py
python tests/test_predictor.py
python tests/test_optimizer.py
```

**Using lencast in your own code**:

```python
import numpy as np
from lencast import FeatureExtractor, LengthPredictor

# Extract features from prompts
extractor = FeatureExtractor()
features = extractor.extract("Explain how TCP congestion control works in detail.")
X = np.array([features.to_vector()])

# Train on your historical data (prompt_features, actual_output_lengths)
predictor = LengthPredictor(safety_percentile=90.0)
predictor.fit(X_train, y_train)

# Predict and get optimal max_tokens
results = predictor.predict(X)
print(f"Predicted: {results[0].predicted_tokens} tokens")
print(f"90th percentile: {results[0].upper_bound} tokens")

optimal_max = predictor.optimal_max_tokens(X)
print(f"Recommended max_tokens: {optimal_max[0]}")

# Save / load for production
predictor.save("model.pkl")
loaded = LengthPredictor.load("model.pkl")
```

## Example Output

```
================================================================
lencast: Output Length Forecasting Demo
================================================================

[1/5] Generating dataset...
  Generated 5000 samples in 0.07s

[2/5] Extracting features...
  Extracted 18 features from 5000 prompts in 0.99s

[3/5] Training predictor...
  Trained in 5.96s

[4/5] Evaluating prediction accuracy...
  MAE:  69.3 tokens
  MAPE: 67.7%
  RMSE: 111.1 tokens
  R2:   0.718
  Truncation rate at optimal max_tokens: 4.4%

  Top 5 features:
    word_count                          0.2921
    max_line_length                     0.1093
    unique_word_ratio                   0.0906
    char_count                          0.0866
    has_explanation_request             0.0781

[5/5] Optimization comparison...

  --- KV Cache Allocation ---
  Fixed  4096: utilization=4.9%, waste= 3,895,606 tokens, truncation=0.0%
  Fixed  2048: utilization=9.8%, waste= 1,847,606 tokens, truncation=0.0%
  Fixed  1024: utilization=19.6%, waste=   823,701 tokens, truncation=0.2%
  Fixed   512: utilization=36.2%, waste=   326,671 tokens, truncation=10.7%
  lencast:      utilization=55.1%, waste=   159,942 tokens, truncation=4.4%

  Estimated cost savings vs fixed-4096 (per 1000 requests):
    Fixed cost:     $122.88
    Predicted cost: $10.69
    Savings:        $112.19 (91.3%)

  --- Batch Scheduling (batch_size=32) ---
  Random order:  throughput=0.04 req/unit, utilization=27.4%
  Length-sorted:  throughput=0.13 req/unit, utilization=92.8%
  Throughput gain: 3.12x
```
