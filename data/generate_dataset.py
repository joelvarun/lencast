"""
Generate a realistic synthetic dataset of (prompt, output_token_count) pairs.

Each prompt is drawn from a distribution of task types (QA, explanation, code
generation, summarization, extraction, creative writing) with output lengths
correlated to prompt features. The correlations mirror patterns observed in
production LLM traffic: explanation requests produce longer outputs, brevity
instructions shorten them, few-shot examples anchor output length near the
example mean, and so on.

Usage:
    python data/generate_dataset.py [--n 5000] [--seed 42] [--output data/dataset.json]
"""

import argparse
import json
import random
from typing import List, Tuple


# Topic pools for template filling
TOPICS = [
    "quantum computing", "neural networks", "compiler optimization",
    "TCP congestion control", "garbage collection algorithms",
    "B-tree indexing", "consistent hashing", "Raft consensus",
    "zero-knowledge proofs", "homomorphic encryption",
    "WebAssembly", "gRPC", "protocol buffers", "eBPF",
    "container orchestration", "service mesh architecture",
    "vector databases", "embedding models", "tokenization",
    "attention mechanisms", "gradient descent", "backpropagation",
    "reinforcement learning", "Monte Carlo tree search",
    "fast Fourier transforms", "Kalman filters", "PID controllers",
    "edge computing", "federated learning", "differential privacy",
    "bloom filters", "skip lists", "red-black trees",
    "HTTP/3 QUIC protocol", "TLS 1.3 handshake",
    "load balancing algorithms", "rate limiting strategies",
    "circuit breaker pattern", "event sourcing", "CQRS",
    "write-ahead logging", "MVCC in databases",
    "LSM trees", "column-oriented storage",
]

ENTITIES = [
    "Google", "Linux kernel", "PostgreSQL", "Redis", "Kubernetes",
    "Python CPython", "V8 engine", "LLVM", "SQLite",
    "Apache Kafka", "Elasticsearch", "Nginx", "Git",
    "Docker", "Terraform", "Prometheus", "Grafana",
]

LANGUAGES = ["Python", "Rust", "Go", "TypeScript", "C++", "Java", "Kotlin"]


def _pick(pool: list) -> str:
    return random.choice(pool)


def _generate_short_qa(rng: random.Random) -> Tuple[str, int]:
    templates = [
        f"What is {_pick(TOPICS)}?",
        f"Define {_pick(TOPICS)} in one sentence.",
        f"Name three advantages of {_pick(TOPICS)}.",
        f"What year was {_pick(ENTITIES)} first released?",
        f"Who created {_pick(ENTITIES)}?",
        f"Is {_pick(TOPICS)} used in {_pick(ENTITIES)}?",
        f"What is the time complexity of {_pick(TOPICS)}?",
        f"Compare {_pick(TOPICS)} and {_pick(TOPICS)} briefly.",
    ]
    prompt = rng.choice(templates)
    length = max(8, int(rng.gauss(40, 18)))
    return prompt, length


def _generate_explanation(rng: random.Random) -> Tuple[str, int]:
    topic = _pick(TOPICS)
    templates = [
        f"Explain how {topic} works in detail.",
        f"Describe the process of {topic} step by step.",
        f"Walk me through {topic} from start to finish.",
        f"Provide a comprehensive overview of {topic}.",
        f"What are the key concepts behind {topic}? Explain each one.",
        f"How does {topic} compare to alternatives? Give a thorough analysis.",
        f"Explain {topic} as if teaching a university course. Cover the fundamentals, then advanced topics.",
    ]
    prompt = rng.choice(templates)
    length = max(80, int(rng.gauss(380, 140)))
    return prompt, length


def _generate_code_request(rng: random.Random) -> Tuple[str, int]:
    lang = _pick(LANGUAGES)
    topic = _pick(TOPICS)
    templates = [
        f"Write a {lang} function that implements {topic}.",
        f"Implement a {lang} class for {topic} with full error handling.",
        f"Write a {lang} script that demonstrates {topic} with example usage.",
        f"Create a {lang} module for {topic}. Include docstrings and type annotations.",
        f"Implement {topic} in {lang}. Include unit tests.",
    ]
    prompt = rng.choice(templates)
    length = max(60, int(rng.gauss(320, 130)))
    return prompt, length


def _generate_summarization(rng: random.Random) -> Tuple[str, int]:
    # Simulate a long context followed by a summarization request
    topic = _pick(TOPICS)
    entity = _pick(ENTITIES)
    context_sentences = rng.randint(8, 25)
    filler = " ".join(
        [
            f"The {topic} subsystem in {entity} handles {_pick(TOPICS)} through a multi-phase pipeline."
            for _ in range(context_sentences)
        ]
    )
    templates = [
        f"Summarize the following text:\n\n{filler}\n\nProvide a concise summary.",
        f"Read the passage below and extract the key points:\n\n{filler}",
        f"TL;DR of this document:\n\n{filler}",
    ]
    prompt = rng.choice(templates)
    # Summaries are shorter, inversely proportional to context length
    base = max(30, int(rng.gauss(90, 35)))
    length = base
    return prompt, length


def _generate_extraction(rng: random.Random) -> Tuple[str, int]:
    topic = _pick(TOPICS)
    templates = [
        f"Extract all technical terms from the following description of {topic} and return them as a JSON array.",
        f"Parse the following log entries and extract error codes in JSON format:\n\n"
        f"2024-01-15 ERROR {topic} failed with code 5012\n"
        f"2024-01-15 WARN {topic} retry attempt 3\n"
        f"2024-01-15 ERROR {topic} timeout after 30s code 5008\n",
        f"From the text below, extract: (1) the main entity, (2) the action, (3) the result.\n\n"
        f"The {_pick(ENTITIES)} team deployed a new {topic} implementation that reduced latency by 40%.",
    ]
    prompt = rng.choice(templates)
    length = max(15, int(rng.gauss(55, 25)))
    return prompt, length


def _generate_creative(rng: random.Random) -> Tuple[str, int]:
    topic = _pick(TOPICS)
    templates = [
        f"Write a short technical blog post about {topic}.",
        f"Draft a design document for implementing {topic} in a production system.",
        f"Write a tutorial on {topic} for intermediate developers.",
        f"Create a FAQ section for {topic} documentation with at least 5 questions.",
    ]
    prompt = rng.choice(templates)
    length = max(100, int(rng.gauss(500, 180)))
    return prompt, length


def _generate_few_shot(rng: random.Random) -> Tuple[str, int]:
    topic = _pick(TOPICS)
    n_examples = rng.randint(1, 5)
    example_lengths = [rng.randint(10, 60) for _ in range(n_examples)]
    examples = []
    for i, elen in enumerate(example_lengths):
        inp = f"Describe {_pick(TOPICS)} in {elen} words."
        out = " ".join(["word"] * elen)
        examples.append(f"Example {i+1}:\nInput: {inp}\nOutput: {out}")
    examples_text = "\n\n".join(examples)
    prompt = (
        f"Follow the pattern shown in the examples below.\n\n"
        f"{examples_text}\n\n"
        f"Now do the same for: Describe {topic}."
    )
    # Output length anchors near mean of example lengths
    mean_ex = sum(example_lengths) / len(example_lengths)
    length = max(10, int(rng.gauss(mean_ex * 1.2, mean_ex * 0.3)))
    return prompt, length


def _apply_brevity_modifier(
    prompt: str, length: int, rng: random.Random
) -> Tuple[str, int]:
    """Randomly prepend a brevity or verbosity instruction and adjust length."""
    roll = rng.random()
    if roll < 0.12:
        prompt = "Be brief. " + prompt
        length = max(8, int(length * rng.uniform(0.3, 0.55)))
    elif roll < 0.24:
        prompt = "Give a detailed and thorough answer. " + prompt
        length = int(length * rng.uniform(1.3, 1.8))
    return prompt, length


GENERATORS = [
    (_generate_short_qa, 0.20),
    (_generate_explanation, 0.20),
    (_generate_code_request, 0.15),
    (_generate_summarization, 0.12),
    (_generate_extraction, 0.10),
    (_generate_creative, 0.10),
    (_generate_few_shot, 0.13),
]


def generate_dataset(
    n: int = 5000, seed: int = 42
) -> List[dict]:
    rng = random.Random(seed)
    random.seed(seed)  # for _pick calls using module-level random

    gen_funcs = [g for g, _ in GENERATORS]
    weights = [w for _, w in GENERATORS]

    samples = []
    for _ in range(n):
        gen = rng.choices(gen_funcs, weights=weights, k=1)[0]
        prompt, length = gen(rng)
        prompt, length = _apply_brevity_modifier(prompt, length, rng)
        # Add mild noise
        length = max(1, length + int(rng.gauss(0, length * 0.08)))
        samples.append({"prompt": prompt, "output_tokens": length})

    return samples


def main():
    parser = argparse.ArgumentParser(description="Generate lencast training dataset")
    parser.add_argument("--n", type=int, default=5000, help="Number of samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output", type=str, default="data/dataset.json", help="Output path"
    )
    args = parser.parse_args()

    samples = generate_dataset(n=args.n, seed=args.seed)
    with open(args.output, "w") as f:
        json.dump(samples, f, indent=2)
    print(f"Generated {len(samples)} samples -> {args.output}")

    # Print distribution summary
    lengths = [s["output_tokens"] for s in samples]
    print(f"  Min: {min(lengths)}, Max: {max(lengths)}, "
          f"Mean: {sum(lengths)/len(lengths):.1f}, "
          f"Median: {sorted(lengths)[len(lengths)//2]}")


if __name__ == "__main__":
    main()
