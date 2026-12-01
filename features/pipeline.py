"""Features team: feature engineering pipeline (follows CONTRACT.md section 3).

Run from the repo root to fit on the training data and save the preprocessor:
    python -m features.pipeline            # fits on data/processed/train.csv
    python -m features.pipeline --sample   # fits on data/sample_data.csv (quick test)
Use "python -m", not "python features/pipeline.py", so the saved file can be loaded later.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

RAW_COLUMNS = [
    "user_id", "book_id", "title", "authors", "original_publication_year",
    "average_rating", "ratings_count", "language_code",
]
DATA_YEAR = 2017  # Goodbooks-10k was published in 2017
ENGLISH = {"eng", "en-US", "en-GB", "en-CA"}

NUMERIC_FEATURES = [
    # from the raw columns
    "original_publication_year", "average_rating", "ratings_count",
    # stateless features made by add_features
    "book_age", "log_ratings_count", "n_authors", "title_length", "is_english",
    # features learned from train ratings made by RatingStats
    "user_mean", "user_n", "book_mean", "book_n",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless features. Same rows, same order, extra columns."""
    out = df.copy()
    year = out["original_publication_year"].fillna(2000)
    out["original_publication_year"] = year
    out["average_rating"] = out["average_rating"].fillna(4.0)
    out["ratings_count"] = out["ratings_count"].fillna(0)
    out["book_age"] = (DATA_YEAR - year).clip(lower=0)
    out["log_ratings_count"] = np.log1p(out["ratings_count"])
    out["n_authors"] = out["authors"].fillna("").str.count(",") + 1
    out["title_length"] = out["title"].fillna("").str.len()
    out["is_english"] = out["language_code"].isin(ENGLISH).astype(int)
    return out


class RatingStats(BaseEstimator, TransformerMixin):
    """Reader and book average ratings, learned from the TRAIN ratings only.

    Averages are smoothed toward the global mean so readers/books with few
    ratings do not get extreme values. While fitting, each row's own rating
    is left out (leave-one-out), so the model cannot just read its answer.
    Unknown readers/books fall back to the global mean (count 0).
    """

    def __init__(self, smoothing=5.0):
        self.smoothing = smoothing

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        g = pd.DataFrame({"user_id": X["user_id"].to_numpy(),
                          "book_id": X["book_id"].to_numpy(), "y": y})
        self.global_mean_ = float(y.mean())
        self.user_sum_ = g.groupby("user_id")["y"].sum()
        self.user_n_ = g.groupby("user_id")["y"].size()
        self.book_sum_ = g.groupby("book_id")["y"].sum()
        self.book_n_ = g.groupby("book_id")["y"].size()
        return self

    def _stats(self, ids, sums, ns, y):
        s = ids.map(sums).fillna(0).to_numpy(float)
        n = ids.map(ns).fillna(0).to_numpy(float)
        if y is not None:  # leave-one-out for the training rows
            s, n = s - y, n - 1
        mean = (s + self.smoothing * self.global_mean_) / (n + self.smoothing)
        return mean, n

    def _make(self, X, y):
        out = X.copy()
        out["user_mean"], out["user_n"] = self._stats(
            X["user_id"], self.user_sum_, self.user_n_, y)
        out["book_mean"], out["book_n"] = self._stats(
            X["book_id"], self.book_sum_, self.book_n_, y)
        return out

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        return self._make(X, np.asarray(y, dtype=float))

    def transform(self, X):
        return self._make(X, None)


def build_pipeline() -> Pipeline:
    """UNFITTED pipeline. Use: pipe.fit(train[RAW_COLUMNS], train["rating"])."""
    return Pipeline([
        ("add_features", FunctionTransformer(add_features)),
        ("rating_stats", RatingStats()),
        ("select", ColumnTransformer([("num", "passthrough", NUMERIC_FEATURES)],
                                     remainder="drop")),
    ])


if __name__ == "__main__":
    # Import the module under its real name, so the saved file can be loaded
    # anywhere with "import features.pipeline" (not tied to __main__).
    from features.pipeline import RAW_COLUMNS as COLS, build_pipeline as make

    path = "data/sample_data.csv" if "--sample" in sys.argv else "data/processed/train.csv"
    train = pd.read_csv(path)
    pipe = make().fit(train[COLS], train["rating"])
    Path("features").mkdir(exist_ok=True)
    joblib.dump(pipe, "features/preprocessor.joblib")
    X = pipe.transform(train[COLS])
    print(f"fitted on {path}: {len(train)} rows -> matrix {X.shape}, NaN: {int(np.isnan(X).sum())}")
    print("saved features/preprocessor.joblib")
