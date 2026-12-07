"""Deploy team: model logic for the API (follows CONTRACT.md section 6).

Kept free of FastAPI so it can be tested on its own. Run from the repo root,
because every path is relative to it.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features.pipeline import RAW_COLUMNS

MODEL_PATH = Path("modeling/best_model.joblib")
METRICS_PATH = Path("modeling/metrics.json")
CATALOG_PATH = Path("data/books_catalog.csv")
# Where we look up which books a reader already rated: the biggest file that exists.
# data/processed/ is not in Git, so the small sample file is the last fallback.
RATINGS_PATHS = [Path("data/processed/cleaned_data.csv"),
                 Path("data/processed/train.csv"),
                 Path("data/sample_data.csv")]
BOOK_COLUMNS = ["book_id", "title", "authors", "original_publication_year",
                "average_rating", "ratings_count", "language_code"]


class Recommender:
    """Loads the model, the book catalogue and the rated-book index once."""

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"{MODEL_PATH} not found. Run from the repo root and train first: "
                "python -m modeling.train")
        self.model = joblib.load(MODEL_PATH)
        self.catalog = pd.read_csv(CATALOG_PATH)
        self.by_id = self.catalog.set_index("book_id", drop=False)
        self.popular = self.catalog.sort_values("ratings_count", ascending=False,
                                                kind="stable")
        # Readers the model has seen. Anyone else is a cold start.
        try:
            self.known_users = set(self.model.named_steps["rating_stats"].user_n_.index)
        except (AttributeError, KeyError):
            self.known_users = None  # unknown model layout: treat everyone as known
        self._load_rated()

    # ---- which books has this reader already rated? ----
    def _load_rated(self):
        path = next((p for p in RATINGS_PATHS if p.exists()), None)
        if path is None:
            self.rated_users = np.array([], dtype=np.int64)
            self.rated_books = np.array([], dtype=np.int64)
            self.ratings_source = None
            return
        df = pd.read_csv(path, usecols=["user_id", "book_id"], dtype="int32")
        df = df.sort_values("user_id", kind="stable")
        self.rated_users = df["user_id"].to_numpy()
        self.rated_books = df["book_id"].to_numpy()
        self.ratings_source = str(path)

    def rated_by(self, user_id):
        lo = np.searchsorted(self.rated_users, user_id, side="left")
        hi = np.searchsorted(self.rated_users, user_id, side="right")
        return self.rated_books[lo:hi]

    def is_cold_start(self, user_id):
        if self.known_users is not None:
            return user_id not in self.known_users
        return len(self.rated_by(user_id)) == 0

    # ---- scoring ----
    def _score(self, user_id, books):
        """books: frame with BOOK_COLUMNS. Returns predicted ratings (clipped 1-5)."""
        X = books[BOOK_COLUMNS].copy()
        X.insert(0, "user_id", user_id)
        return np.clip(self.model.predict(X[RAW_COLUMNS]), 1.0, 5.0)

    def predict(self, user_id, book_id):
        if book_id in self.by_id.index:
            book = self.by_id.loc[[book_id], BOOK_COLUMNS]
        else:  # unknown book: the pipeline fills the missing fields with global values
            book = pd.DataFrame([{"book_id": book_id}], columns=BOOK_COLUMNS)
        return float(self._score(user_id, book)[0])

    def recommend(self, user_id, n):
        if self.is_cold_start(user_id):  # no history: most popular books
            top = self.popular.head(n)
            scores = top["average_rating"].to_numpy(float)
        else:
            rated = self.rated_by(user_id)
            cand = self.catalog[~self.catalog["book_id"].isin(rated)]
            all_scores = self._score(user_id, cand)
            order = np.argsort(-all_scores, kind="stable")[:n]
            top, scores = cand.iloc[order], all_scores[order]
        return [{"book_id": int(b), "title": str(t), "authors": str(a),
                 "predicted_rating": float(s)}
                for b, t, a, s in zip(top["book_id"], top["title"], top["authors"], scores)]