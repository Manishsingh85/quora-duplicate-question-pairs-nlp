"""Reproducible Quora-style duplicate & non-duplicate question pair generator."""

from __future__ import annotations

import random
from pathlib import Path
import pandas as pd

SEED = 42

DUPLICATE_GROUPS = [
    [
        "How can I learn Python programming quickly?",
        "What is the fastest way to learn Python?",
        "How do I master Python in a short time?",
        "What are the best ways to learn Python fast?",
    ],
    [
        "Which is the best laptop for data science in 2025?",
        "What laptop should I buy for machine learning and data science?",
        "What are the top laptops recommended for data science work?",
    ],
    [
        "How do I prepare for data analyst interviews?",
        "What is the best way to crack a data analyst interview?",
        "How should I study for an entry-level data analyst role?",
    ],
    [
        "Why is SQL important for data engineering?",
        "What makes SQL essential for data engineers?",
        "How critical is SQL knowledge in data engineering?",
    ],
    [
        "How can I lose weight naturally without supplements?",
        "What are natural ways to reduce body weight safely?",
        "How do I lose weight fast using natural methods?",
    ],
    [
        "What is the difference between AI and machine learning?",
        "How does artificial intelligence differ from machine learning?",
        "Can someone explain AI vs ML in simple terms?",
    ],
    [
        "How do I improve my English speaking skills?",
        "What is the best way to become fluent in spoken English?",
        "How can I practice speaking English more effectively?",
    ],
    [
        "What are the best investment options for beginners?",
        "Where should a beginner start investing money?",
        "How do I start investing as a complete beginner?",
    ],
]

NON_DUPLICATE_PAIRS = [
    ("How can I learn Python programming quickly?", "What is the best framework for Java web development?"),
    ("Which is the best laptop for data science?", "How do I replace a MacBook battery?"),
    ("How do I prepare for data analyst interviews?", "What is the salary of a civil engineer in India?"),
    ("Why is SQL important for data engineering?", "How does HTTP/2 improve website latency?"),
    ("How can I lose weight naturally?", "What are the best high-protein vegetarian recipes?"),
    ("What is the difference between AI and machine learning?", "How do I install Docker on Ubuntu?"),
    ("How do I improve my English speaking skills?", "Which country has the highest GDP per capita?"),
    ("What are the best investment options for beginners?", "How do I file income tax returns online?"),
    ("What is the capital of France?", "What is the population of Germany?"),
    ("How do I build a REST API in FastAPI?", "How do I create a pivot table in Excel?"),
]


def generate_quora_dataset(output_path: Path, n_samples: int = 1500, seed: int = SEED) -> pd.DataFrame:
    """Generate a realistic Kaggle-schema Quora question pairs dataset."""
    rng = random.Random(seed)
    rows = []
    qid = 1

    for idx in range(1, n_samples + 1):
        is_dup = 1 if idx % 2 == 0 else 0
        if is_dup:
            group = rng.choice(DUPLICATE_GROUPS)
            q1, q2 = rng.sample(group, 2)
        else:
            if rng.random() < 0.5:
                q1, q2 = rng.choice(NON_DUPLICATE_PAIRS)
            else:
                g1, g2 = rng.sample(DUPLICATE_GROUPS, 2)
                q1 = rng.choice(g1)
                q2 = rng.choice(g2)

        rows.append({
            "id": idx,
            "qid1": qid,
            "qid2": qid + 1,
            "question1": q1,
            "question2": q2,
            "is_duplicate": is_dup,
        })
        qid += 2

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df
