"""Feature engineering module: extracts 22 statistical & semantic text features."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
import numpy as np
import pandas as pd

SAFE_DIV = 1e-4

STOP_WORDS = {
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "it", "they", "them",
    "what", "which", "who", "this", "that", "am", "is", "are", "was", "were", "be",
    "been", "have", "has", "had", "do", "does", "did", "a", "an", "the", "and", "but",
    "if", "or", "because", "as", "of", "at", "by", "for", "with", "about", "into",
    "to", "from", "in", "out", "on", "off", "how", "why", "when", "where", "can", "should",
}

FEATURE_NAMES = [
    # 7 Basic statistical features
    "q1_len", "q2_len", "q1_num_words", "q2_num_words",
    "word_common", "word_total", "word_share",
    # 8 Token overlap features
    "cwc_min", "cwc_max", "csc_min", "csc_max",
    "ctc_min", "ctc_max", "last_word_eq", "first_word_eq",
    # 3 Length & substring features
    "abs_len_diff", "mean_len", "longest_substr_ratio",
    # 4 Fuzzy / sequence similarity features
    "fuzz_ratio", "fuzz_partial_ratio", "token_sort_ratio", "token_set_ratio",
]


def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _longest_common_substring_len(s1: str, s2: str) -> int:
    match = SequenceMatcher(None, s1, s2).find_longest_match(0, len(s1), 0, len(s2))
    return match.size


def extract_pair_features(q1_raw: str, q2_raw: str) -> list[float]:
    """Compute all 22 statistical & semantic text features for a question pair."""
    q1 = preprocess_text(q1_raw)
    q2 = preprocess_text(q2_raw)

    q1_len = len(q1)
    q2_len = len(q2)

    q1_words = q1.split()
    q2_words = q2.split()

    q1_num_words = len(q1_words)
    q2_num_words = len(q2_words)

    w1_set = set(q1_words)
    w2_set = set(q2_words)
    word_common = len(w1_set & w2_set)
    word_total = len(w1_set) + len(w2_set)
    word_share = round(word_common / (word_total + SAFE_DIV), 4)

    # Non-stopword (content) and stopword tokens
    q1_nonstop = w1_set - STOP_WORDS
    q2_nonstop = w2_set - STOP_WORDS
    q1_stop = w1_set & STOP_WORDS
    q2_stop = w2_set & STOP_WORDS

    common_nonstop = len(q1_nonstop & q2_nonstop)
    common_stop = len(q1_stop & q2_stop)
    common_tokens = len(w1_set & w2_set)

    cwc_min = common_nonstop / (min(len(q1_nonstop), len(q2_nonstop)) + SAFE_DIV)
    cwc_max = common_nonstop / (max(len(q1_nonstop), len(q2_nonstop)) + SAFE_DIV)
    csc_min = common_stop / (min(len(q1_stop), len(q2_stop)) + SAFE_DIV)
    csc_max = common_stop / (max(len(q1_stop), len(q2_stop)) + SAFE_DIV)
    ctc_min = common_tokens / (min(q1_num_words, q2_num_words) + SAFE_DIV)
    ctc_max = common_tokens / (max(q1_num_words, q2_num_words) + SAFE_DIV)

    last_word_eq = float(bool(q1_words and q2_words and q1_words[-1] == q2_words[-1]))
    first_word_eq = float(bool(q1_words and q2_words and q1_words[0] == q2_words[0]))

    abs_len_diff = abs(q1_num_words - q2_num_words)
    mean_len = (q1_num_words + q2_num_words) / 2.0
    lcs_len = _longest_common_substring_len(q1, q2)
    longest_substr_ratio = lcs_len / (min(q1_len, q2_len) + 1)

    # Fuzzy / Sequence ratios (0-100 scale)
    fuzz_ratio = SequenceMatcher(None, q1, q2).ratio() * 100.0
    shorter, longer = (q1, q2) if len(q1) <= len(q2) else (q2, q1)
    fuzz_partial_ratio = (
        SequenceMatcher(None, shorter, longer).find_longest_match(0, len(shorter), 0, len(longer)).size
        / (len(shorter) + SAFE_DIV)
        * 100.0
    )
    q1_sorted = " ".join(sorted(q1_words))
    q2_sorted = " ".join(sorted(q2_words))
    token_sort_ratio = SequenceMatcher(None, q1_sorted, q2_sorted).ratio() * 100.0

    inter = " ".join(sorted(w1_set & w2_set))
    union_1 = " ".join(sorted(w1_set))
    union_2 = " ".join(sorted(w2_set))
    token_set_ratio = max(
        SequenceMatcher(None, inter, union_1).ratio(),
        SequenceMatcher(None, inter, union_2).ratio(),
        SequenceMatcher(None, union_1, union_2).ratio(),
    ) * 100.0

    return [
        float(q1_len), float(q2_len), float(q1_num_words), float(q2_num_words),
        float(word_common), float(word_total), float(word_share),
        float(cwc_min), float(cwc_max), float(csc_min), float(csc_max),
        float(ctc_min), float(ctc_max), last_word_eq, first_word_eq,
        float(abs_len_diff), float(mean_len), float(longest_substr_ratio),
        float(fuzz_ratio), float(fuzz_partial_ratio), float(token_sort_ratio), float(token_set_ratio),
    ]


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extract the (N, 22) feature matrix for a DataFrame with question1 & question2."""
    features = [
        extract_pair_features(q1, q2)
        for q1, q2 in zip(df["question1"], df["question2"])
    ]
    return np.array(features, dtype=np.float64)
