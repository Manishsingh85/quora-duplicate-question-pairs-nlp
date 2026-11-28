"""Unit and integration tests for Quora Duplicate Question Pairs NLP pipeline."""

import joblib

from src.features import FEATURE_NAMES, extract_pair_features
from src.train import MODEL_PATH, predict_pair, train_model


def test_extract_pair_features_returns_22_values():
    feats = extract_pair_features(
        "How can I learn Python programming quickly?",
        "What is the fastest way to learn Python?",
    )
    assert len(feats) == 22
    assert len(FEATURE_NAMES) == 22
    assert feats[4] >= 2  # word_common ('learn', 'python')


def test_train_and_predict_end_to_end():
    metrics = train_model()
    assert metrics["accuracy"] >= 0.78
    assert MODEL_PATH.exists()

    bundle = joblib.load(MODEL_PATH)
    pred_dup, prob_dup = predict_pair(
        bundle,
        "How can I learn Python programming quickly?",
        "What is the fastest way to learn Python?",
    )
    pred_non, prob_non = predict_pair(
        bundle,
        "What is the capital of France?",
        "How do I create a pivot table in Excel?",
    )
    assert pred_dup == 1 and prob_dup >= 0.5
    assert pred_non == 0 and prob_non < 0.5
