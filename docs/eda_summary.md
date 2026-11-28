# Quora Question Pairs — EDA & Feature Summary

## Dataset Overview
- **Total Question Pairs:** `1,500`
- **Duplicate Pairs (`is_duplicate = 1`):** `750` (`50.0%`)
- **Non-Duplicate Pairs (`is_duplicate = 0`):** `750` (`50.0%`)
- **Average Question Length (Words):** Q1 = `8.49` | Q2 = `8.59`

## Key Discriminative Signal
- **Mean `word_share` (Duplicates):** `0.1346`
- **Mean `word_share` (Non-Duplicates):** `0.0646`

## 22 Engineered Features
`q1_len`, `q2_len`, `q1_num_words`, `q2_num_words`, `word_common`, `word_total`, `word_share`, `cwc_min`, `cwc_max`, `csc_min`, `csc_max`, `ctc_min`, `ctc_max`, `last_word_eq`, `first_word_eq`, `abs_len_diff`, `mean_len`, `longest_substr_ratio`, `fuzz_ratio`, `fuzz_partial_ratio`, `token_sort_ratio`, `token_set_ratio`
