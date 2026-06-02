"""Tests for feature extraction."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lencast.features import FeatureExtractor, PromptFeatures


def test_basic_extraction():
    ext = FeatureExtractor()
    feats = ext.extract("What is quantum computing?")
    assert feats.token_count > 0
    assert feats.question_count == 1
    assert feats.has_json_request == 0.0


def test_json_detection():
    ext = FeatureExtractor()
    feats = ext.extract("Return the answer as a JSON object.")
    assert feats.has_json_request == 1.0


def test_brevity_detection():
    ext = FeatureExtractor()
    feats = ext.extract("Be brief. What is TCP?")
    assert feats.has_brevity_instruction == 1.0


def test_code_detection():
    ext = FeatureExtractor()
    feats = ext.extract("Write a Python function that sorts a list.")
    assert feats.has_code_request == 1.0


def test_explanation_detection():
    ext = FeatureExtractor()
    feats = ext.extract("Explain how garbage collection works in Java.")
    assert feats.has_explanation_request == 1.0


def test_vector_length():
    ext = FeatureExtractor()
    feats = ext.extract("Hello world.")
    vec = feats.to_vector()
    assert len(vec) == len(PromptFeatures.feature_names())
    assert len(vec) == 18


def test_batch_extraction():
    ext = FeatureExtractor()
    prompts = ["What is X?", "Explain Y.", "Write code for Z."]
    batch = ext.extract_batch(prompts)
    assert len(batch) == 3
    for f in batch:
        assert isinstance(f, PromptFeatures)


if __name__ == "__main__":
    test_basic_extraction()
    test_json_detection()
    test_brevity_detection()
    test_code_detection()
    test_explanation_detection()
    test_vector_length()
    test_batch_extraction()
    print("All feature tests passed.")
