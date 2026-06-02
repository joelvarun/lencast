"""Feature extraction from LLM prompts for output length prediction."""

import re
from dataclasses import dataclass, fields
from typing import List

import tiktoken


FEATURE_NAMES = [
    "token_count",
    "char_count",
    "word_count",
    "sentence_count",
    "question_count",
    "has_json_request",
    "has_list_request",
    "has_code_request",
    "has_explanation_request",
    "has_brevity_instruction",
    "has_verbosity_instruction",
    "few_shot_count",
    "avg_example_response_tokens",
    "max_line_length",
    "unique_word_ratio",
    "avg_word_length",
    "newline_count",
    "numeric_token_ratio",
]


@dataclass
class PromptFeatures:
    """Feature vector extracted from an LLM prompt."""

    token_count: float
    char_count: float
    word_count: float
    sentence_count: float
    question_count: float
    has_json_request: float
    has_list_request: float
    has_code_request: float
    has_explanation_request: float
    has_brevity_instruction: float
    has_verbosity_instruction: float
    few_shot_count: float
    avg_example_response_tokens: float
    max_line_length: float
    unique_word_ratio: float
    avg_word_length: float
    newline_count: float
    numeric_token_ratio: float

    def to_vector(self) -> List[float]:
        return [getattr(self, f.name) for f in fields(self)]

    @staticmethod
    def feature_names() -> List[str]:
        return list(FEATURE_NAMES)


_JSON_KEYWORDS = {"json", "json format", "json object", "json schema", "json array"}
_LIST_KEYWORDS = {"list", "enumerate", "bullet point", "numbered list", "itemize"}
_CODE_KEYWORDS = {"code", "function", "implement", "write a program", "script", "class definition"}
_EXPLAIN_KEYWORDS = {"explain", "describe", "elaborate", "walk me through", "how does", "why does"}
_BRIEF_KEYWORDS = {"brief", "short", "concise", "succinct", "one sentence", "one word", "tl;dr", "briefly"}
_VERBOSE_KEYWORDS = {"detailed", "comprehensive", "thorough", "in depth", "in-depth", "exhaustive", "lengthy"}


class FeatureExtractor:
    """Extracts predictive features from LLM prompts."""

    def __init__(self, encoding_name: str = "cl100k_base"):
        self._enc = tiktoken.get_encoding(encoding_name)

    def extract(self, prompt: str) -> PromptFeatures:
        tokens = self._enc.encode(prompt)
        words = prompt.split()
        sentences = [s for s in re.split(r"[.!?]+", prompt) if s.strip()]
        lines = prompt.split("\n")
        lower = prompt.lower()

        # Keyword detection
        has_json = any(kw in lower for kw in _JSON_KEYWORDS)
        has_list = any(kw in lower for kw in _LIST_KEYWORDS)
        has_code = any(kw in lower for kw in _CODE_KEYWORDS)
        has_explain = any(kw in lower for kw in _EXPLAIN_KEYWORDS)
        has_brief = any(kw in lower for kw in _BRIEF_KEYWORDS)
        has_verbose = any(kw in lower for kw in _VERBOSE_KEYWORDS)

        # Few-shot detection: count "Example:", "Input:", "Q:" patterns
        example_markers = re.findall(
            r"(?:example\s*\d*\s*:|input\s*:|output\s*:|q\s*:|a\s*:)", lower
        )
        few_shot_count = max(0, len(example_markers) // 2)

        # Average example response token count
        example_responses = re.findall(
            r"(?:output|answer|a)\s*:\s*(.+?)(?:\n\n|\n(?=[A-Z])|$)",
            prompt,
            re.IGNORECASE | re.DOTALL,
        )
        avg_example_tokens = 0.0
        if example_responses:
            total = sum(len(self._enc.encode(r.strip())) for r in example_responses)
            avg_example_tokens = total / len(example_responses)

        # Word statistics
        word_lengths = [len(w) for w in words] if words else [0]
        unique_words = set(w.lower() for w in words)
        unique_ratio = len(unique_words) / max(len(words), 1)
        avg_word_len = sum(word_lengths) / max(len(word_lengths), 1)

        # Numeric token ratio
        numeric_words = [w for w in words if re.match(r"^[\d.,]+$", w)]
        numeric_ratio = len(numeric_words) / max(len(words), 1)

        return PromptFeatures(
            token_count=float(len(tokens)),
            char_count=float(len(prompt)),
            word_count=float(len(words)),
            sentence_count=float(len(sentences)),
            question_count=float(prompt.count("?")),
            has_json_request=float(has_json),
            has_list_request=float(has_list),
            has_code_request=float(has_code),
            has_explanation_request=float(has_explain),
            has_brevity_instruction=float(has_brief),
            has_verbosity_instruction=float(has_verbose),
            few_shot_count=float(few_shot_count),
            avg_example_response_tokens=avg_example_tokens,
            max_line_length=float(max((len(line) for line in lines), default=0)),
            unique_word_ratio=unique_ratio,
            avg_word_length=avg_word_len,
            newline_count=float(prompt.count("\n")),
            numeric_token_ratio=numeric_ratio,
        )

    def extract_batch(self, prompts: List[str]) -> List[PromptFeatures]:
        return [self.extract(p) for p in prompts]
