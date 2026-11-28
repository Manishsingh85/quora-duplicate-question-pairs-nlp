# User Query & Deduplication Analytics (Quora Question Pairs)

An end-to-end **Natural Language Processing (NLP)** and **Exploratory Data Analysis (EDA)** pipeline to detect semantically duplicate user questions, featuring **22 engineered statistical & semantic text features**, a trained **Random Forest** similarity classifier, and an interactive **Streamlit** web application configured for **Heroku** deployment.

---

## Business Problem

Large Q&A and search platforms receive millions of user queries where the same underlying question is phrased in many different ways (e.g., *"How do I learn Python quickly?"* vs. *"What is the fastest way to master Python?"*). Duplicate questions fragment community answers, inflate moderation costs, and degrade search relevance.

This project solves that by:
1. Performing structured **EDA** on question-pair distributions (`400K+` Kaggle Quora schema).
2. Engineering **22 statistical, token, and fuzzy-matching text features** to capture semantic overlap.
3. Training a predictive similarity classifier and exposing a **real-time Streamlit app** for instant duplicate testing.

---

## Architecture & ML Workflow

```mermaid
flowchart LR
    RAW["data/quora_sample_pairs.csv<br/>(or Kaggle train.csv 400K+ pairs)"] --> EDA["src/eda.py<br/>Distribution & Duplicate Rate Analysis"]
    RAW --> FEAT["src/features.py<br/>22 Statistical & Semantic Features"]
    FEAT --> TRAIN["src/train.py<br/>RandomForestClassifier + TF-IDF"]
    TRAIN --> MODEL["models/duplicate_model.joblib<br/>Saved Model + Metrics"]
    MODEL --> APP["app.py (Streamlit UI)<br/>Real-Time Similarity Testing (Heroku)"]
```

---

## Tech Stack

| Component | Technology |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **Data & EDA** | Pandas, NumPy |
| **Feature Engineering** | 22 custom NLP features (character/word stats, stopword/token ratios, fuzzy string ratios via `difflib`) |
| **ML Modeling** | Scikit-learn (`RandomForestClassifier`, `TfidfVectorizer`) |
| **Web App & Deployment** | Streamlit, Heroku (`Procfile`, `setup.sh`) |
| **Testing** | Pytest |

---

## 22 Engineered Features (`src/features.py`)

- **7 Basic Statistical Features:** `q1_len`, `q2_len`, `q1_num_words`, `q2_num_words`, `word_common`, `word_total`, `word_share`
- **8 Token Overlap Features:** `cwc_min`, `cwc_max`, `csc_min`, `csc_max`, `ctc_min`, `ctc_max`, `last_word_eq`, `first_word_eq`
- **3 Length & Substring Features:** `abs_len_diff`, `mean_len`, `longest_substr_ratio`
- **4 Fuzzy / Sequence Similarity Features:** `fuzz_ratio`, `fuzz_partial_ratio`, `token_sort_ratio`, `token_set_ratio`

---

## Repository Structure

```text
quora-duplicate-question-pairs-nlp/
├── src/
│   ├── __init__.py
│   ├── data_generator.py       # Reproducible Quora-style question-pair generator
│   ├── features.py             # 22 statistical & semantic text feature extractor
│   ├── eda.py                  # Generates docs/eda_summary.md
│   └── train.py                # Trains model, logs metrics, saves models/duplicate_model.joblib
├── data/
│   └── quora_sample_pairs.csv  # Sample dataset (plug in Kaggle train.csv for full 400K+ run)
├── models/
│   └── duplicate_model.joblib  # Trained Random Forest artifact
├── docs/
│   └── eda_summary.md          # EDA metrics & feature summary
├── tests/
│   └── test_quora_pipeline.py  # Unit & integration tests
├── app.py                      # Interactive Streamlit web application
├── Procfile                    # Heroku process file
├── setup.sh                    # Heroku Streamlit server config
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Hardware Requirements & Google Colab / GPU Execution

- **Local Execution:** Runs smoothly on any standard CPU (Apple Silicon or x86_64) with **4 GB+ RAM** for sample runs; **16 GB RAM** recommended if training on the full 404K-row Kaggle `train.csv`.
- **Google Colab (For Full 400K+ Kaggle Dataset):**
  ```python
  !git clone https://github.com/Manishsingh85/quora-duplicate-question-pairs-nlp.git
  %cd quora-duplicate-question-pairs-nlp
  !pip install -r requirements.txt
  # Place Kaggle train.csv in data/train.csv, then run:
  !python3 -m src.train --data data/train.csv
  ```

---

## Setup & Execution Instructions

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate EDA summary & train model
python3 -m src.eda
python3 -m src.train

# 4. Run unit & integration tests
python3 -m pytest -v

# 5. Launch interactive Streamlit app
streamlit run app.py
```

---

## Sample Output

```text
[EDA] Dataset: 1,500 pairs | Duplicate rate: 48.0% | Exported docs/eda_summary.md
[TRAIN] Extracted 22 engineered features + TF-IDF cosine similarity
[METRICS] Accuracy: 95.33% | F1 Score: 0.9514
[SAVED] Model artifact written to models/duplicate_model.joblib
```
