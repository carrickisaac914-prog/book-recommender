"""Data team: clean Goodbooks-10k and make cleaned_data / train / test / sample files.

Run from the repo root:  python data/clean.py
Reads:  data/raw/ratings.csv, data/raw/books.csv
Writes: data/processed/cleaned_data.csv, train.csv, test.csv,
        data/sample_data.csv and data/books_catalog.csv
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

RAW = Path("data/raw")
OUT = Path("data/processed")
SEED = 42  # fixed so the split never changes
BOOK_COLS = ["book_id", "title", "authors", "original_publication_year",
             "average_rating", "ratings_count", "language_code"]

OUT.mkdir(parents=True, exist_ok=True)

ratings = pd.read_csv(RAW / "ratings.csv")          # user_id, book_id, rating
books = pd.read_csv(RAW / "books.csv")[BOOK_COLS]
print("raw ratings:", ratings.shape, "| books:", books.shape)

# --- clean ---
ratings = ratings.dropna(subset=["user_id", "book_id", "rating"])
ratings = ratings.drop_duplicates(subset=["user_id", "book_id"])
ratings = ratings[ratings["rating"].between(1, 5)]
books = books.drop_duplicates(subset="book_id")
books["language_code"] = books["language_code"].fillna("unknown")
books["original_publication_year"] = books["original_publication_year"].fillna(
    books["original_publication_year"].median())

# keep readers with at least 5 ratings
counts = ratings["user_id"].value_counts()
ratings = ratings[ratings["user_id"].isin(counts[counts >= 5].index)]

# small book catalogue for the deploy team (10,000 rows, safe to commit)
books.to_csv("data/books_catalog.csv", index=False)

# --- join ratings with book details ---
data = ratings.merge(books, on="book_id", how="inner")
print("cleaned:", data.shape)

# --- one fixed split ---
train, test = train_test_split(data, test_size=0.2, random_state=SEED)
data.to_csv(OUT / "cleaned_data.csv", index=False)
train.to_csv(OUT / "train.csv", index=False)
test.to_csv(OUT / "test.csv", index=False)
train.sample(n=min(5000, len(train)), random_state=SEED).to_csv(
    "data/sample_data.csv", index=False)

print("train:", train.shape, "| test:", test.shape)
print("rating distribution:\n", data["rating"].value_counts().sort_index())
for f in ["cleaned_data.csv", "train.csv", "test.csv"]:
    print(f, round((OUT / f).stat().st_size / 1e6, 1), "MB")
