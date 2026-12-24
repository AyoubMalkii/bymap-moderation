"""Step 2 of the cascade: character n-gram TF-IDF + logistic regression.

Why this model
- Derja is written with no fixed spelling, in two scripts. Character n-grams
  (2 to 5 characters inside word boundaries) match "mte3ek" / "mta3ek" or
  "barcha" / "barsha" without a lexicon, where a word-level model would see
  unrelated tokens.
- With a few hundred labelled texts, a linear model is far less likely to
  overfit than a fine-tuned transformer, trains in seconds on a CPU, and its
  weights can be inspected to explain a decision.
- Logistic regression gives probabilities, which the cascade needs to decide
  when to hand off to a human.
"""
from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .normalize import normalize

LABELS = ["acceptable", "hateful", "scam", "spam"]
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "model.joblib"


def build_pipeline(seed: int = 42, alpha: float = 0.1) -> Pipeline:
    """alpha = 1/C (inverse regularisation strength, scikit-learn >= 1.10 naming)."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=normalize,
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    alpha=alpha,
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=seed,
                ),
            ),
        ]
    )


def save(pipeline: Pipeline, path: Path = DEFAULT_MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)


def load(path: Path = DEFAULT_MODEL_PATH) -> Pipeline:
    return joblib.load(path)
