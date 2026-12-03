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
    # features learned from train ratings made by RatingStats (out-of-fold)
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
    ratings do not get extreme values.

    To stop the model from reading its own answer, the training rows use
    OUT-OF-FOLD averages: the rows are split into `n_folds` parts, and the
    average for a row is computed from the OTHER parts only. (Plain
    leave-one-out is not safe for tree models: they can decode the answer
    from it.) `user_n` / `book_n` are plain counts and do not depend on the
    rating, so they use all training rows. Unknown readers/books fall back
    to the global mean (count 0).
    """

    def __init__(self, smoothing=5.0, n_folds=5, seed=42):
        self.smoothing = smoothing
        self.n_folds = n_folds
        self.seed = seed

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

    def _mean(self, s, n):
        return (s + self.smoothing * self.global_mean_) / (n + self.smoothing)

    def _make(self, X, mean_u, mean_b):
        out = X.copy()
        out["user_mean"], out["book_mean"] = mean_u, mean_b
        out["user_n"] = X["user_id"].map(self.user_n_).fillna(0).to_numpy(float)
        out["book_n"] = X["book_id"].map(self.book_n_).fillna(0).to_numpy(float)
        return out

    def _full(self, ids, sums, ns):
        s = ids.map(sums).fillna(0).to_numpy(float)
        n = ids.map(ns).fillna(0).to_numpy(float)
        return self._mean(s, n)

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        y = np.asarray(y, dtype=float)
        folds = np.random.default_rng(self.seed).integers(0, self.n_folds, len(X))
        mean_u = np.empty(len(X))
        mean_b = np.empty(len(X))
        for k in range(self.n_folds):
            m = folds == k
            part = pd.DataFrame({"user_id": X["user_id"].to_numpy()[m],
                                 "book_id": X["book_id"].to_numpy()[m], "y": y[m]})
            for key, tot_s, tot_n, dest in (("user_id", self.user_sum_, self.user_n_, mean_u),
                                            ("book_id", self.book_sum_, self.book_n_, mean_b)):
                ids = X[key].iloc[np.flatnonzero(m)]
                fs = part.groupby(key)["y"].sum()
                fn = part.groupby(key)["y"].size()
                s = ids.map(tot_s).fillna(0).to_numpy(float) - ids.map(fs).fillna(0).to_numpy(float)
                n = ids.map(tot_n).fillna(0).to_numpy(float) - ids.map(fn).fillna(0).to_numpy(float)
                dest[m] = self._mean(s, n)
        return self._make(X, mean_u, mean_b)

    def transform(self, X):
        return self._make(X, self._full(X["user_id"], self.user_sum_, self.user_n_),
                          self._full(X["book_id"], self.book_sum_, self.book_n_))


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
