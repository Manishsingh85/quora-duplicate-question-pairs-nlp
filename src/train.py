"""Model training & evaluation for Quora Duplicate Question Pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split

from src.data_generator import generate_quora_dataset
from src.features import build_feature_matrix, extract_pair_features, preprocess_text

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA = BASE_DIR / "data" / "quora_sample_pairs.csv"
MODEL_PATH = BASE_DIR / "models" / "duplicate_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"


def compute_tfidf_cosine(q1_series: pd.Series, q2_series: pd.Series, vectorizer: TfidfVectorizer | None = None):
    """Fit/transform TF-IDF and return row-wise cosine similarity feature."""
    q1_clean = q1_series.fillna("").apply(preprocess_text)
    q2_clean = q2_series.fillna("").apply(preprocess_text)

    if vectorizer is None:
        vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
        vectorizer.fit(pd.concat([q1_clean, q2_clean], ignore_index=True))

    v1 = vectorizer.transform(q1_clean)
    v2 = vectorizer.transform(q2_clean)
    # Row-wise dot product of L2-normalized TF-IDF vectors = cosine similarity
    cos_sim = np.asarray(v1.multiply(v2).sum(axis=1)).ravel()
    return cos_sim.reshape(-1, 1), vectorizer


def predict_pair(bundle: dict, q1: str, q2: str) -> tuple[int, float]:
    """Predict duplicate (1/0) and probability for a single question pair."""
    feats = np.array([extract_pair_features(q1, q2)], dtype=np.float64)
    v1 = bundle["vectorizer"].transform([preprocess_text(q1)])
    v2 = bundle["vectorizer"].transform([preprocess_text(q2)])
    cos_sim = np.asarray(v1.multiply(v2).sum(axis=1)).reshape(-1, 1)
    X = np.hstack([feats, cos_sim])
    prob = float(bundle["model"].predict_proba(X)[0][1])
    pred = int(prob >= 0.5)
    return pred, prob


def train_model(data_path: Path = DEFAULT_DATA) -> dict:
    if not data_path.exists():
        df = generate_quora_dataset(data_path)
    else:
        df = pd.read_csv(data_path).dropna(subset=["question1", "question2", "is_duplicate"])

    X_hand = build_feature_matrix(df)
    y = df["is_duplicate"].astype(int).values

    idx_train, idx_test = train_test_split(
        np.arange(len(df)), test_size=0.2, random_state=42, stratify=y
    )

    cos_train, vectorizer = compute_tfidf_cosine(
        df.iloc[idx_train]["question1"], df.iloc[idx_train]["question2"]
    )
    cos_test, _ = compute_tfidf_cosine(
        df.iloc[idx_test]["question1"], df.iloc[idx_test]["question2"], vectorizer=vectorizer
    )

    X_train = np.hstack([X_hand[idx_train], cos_train])
    X_test = np.hstack([X_hand[idx_test], cos_test])
    y_train, y_test = y[idx_train], y[idx_test]

    clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = round(float(accuracy_score(y_test, y_pred)), 4)
    f1 = round(float(f1_score(y_test, y_pred)), 4)
    metrics = {
        "train_samples": int(len(idx_train)),
        "test_samples": int(len(idx_test)),
        "num_features": int(X_train.shape[1]),
        "accuracy": acc,
        "f1_score": f1,
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "vectorizer": vectorizer}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"[TRAIN] Extracted 22 engineered features + TF-IDF cosine similarity")
    print(f"[METRICS] Accuracy: {acc * 100:.2f}% | F1 Score: {f1:.4f}")
    print(f"[SAVED] Model artifact written to {MODEL_PATH}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    train_model(args.data)
