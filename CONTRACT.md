# CONTRACT.md - Book Recommendation System

This file is the **single source of truth** for file paths, columns and function signatures. If something here must change, **stop and ask the lead**. The lead updates this file, and every team then pulls the new version.

Global rules:

- Python 3.11, random seed **42** everywhere.
- Paths are relative to the repo root. Run every script from the repo root.
- Target column: `rating` (integer 1-5). Primary metric: **MAE**. Secondary: **RMSE**.
- `train.csv` and `test.csv` are created once by the data team and never changed.
- Never fit anything on `test.csv`. It is used only for the final scores.

## 1. Data schema

Every row of `cleaned_data.csv`, `train.csv`, `test.csv` and `sample_data.csv` is one rating:

| Column | Type | Meaning |
|--------|------|---------|
| `user_id` | int | reader id |
| `book_id` | int | book id |
| `rating` | int (1-5) | **target** |
| `title` | str | book title |
| `authors` | str | authors, comma separated |
| `original_publication_year` | float | year first published (missing values filled with the median) |
| `average_rating` | float | the book's average rating on Goodreads |
| `ratings_count` | int | number of ratings the book has on Goodreads |
| `language_code` | str | e.g. `eng`, `unknown` if missing |

`RAW_COLUMNS` (inputs the model sees) = all columns above except `rating`.

Sizes: 5,976,479 rows in total. `train.csv` has 4,781,183 rows and `test.csv` has 1,195,296 rows.

## 2. Files each team produces

| Team | File | Notes |
|------|------|-------|
| data | `data/processed/cleaned_data.csv`, `train.csv`, `test.csv` | too big for Git: shared by Drive link, listed in `data/README.md` |
| data | `data/sample_data.csv` | 5,000 rows from train, committed to Git, used for early work |
| data | `data/books_catalog.csv` | one row per book, columns `book_id`, `title`, `authors`, `original_publication_year`, `average_rating`, `ratings_count`, `language_code`. Committed to Git. |
| features | `features/pipeline.py`, `features/preprocessor.joblib` | see section 3 |
| modeling | `modeling/train.py`, `modeling/best_model.joblib`, `modeling/metrics.json` | see sections 4 and 5 |
| deploy | `deploy/api.py`, `deploy/app.py` | see section 6 |

## 3. features/pipeline.py

```python
RAW_COLUMNS: list[str]   # the columns listed in section 1, without "rating"

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless features. Takes a frame with RAW_COLUMNS, returns it with extra
    columns (e.g. book_age, log_ratings_count, n_authors, title_length).
    Must not change the number or order of rows."""

def build_pipeline() -> sklearn.pipeline.Pipeline:
    """Returns an UNFITTED pipeline: add_features -> encoding/scaling.
    pipeline.fit(X, y) and pipeline.transform(X) must work, where
    X = train_df[RAW_COLUMNS] and y = train_df["rating"].
    transform() returns a numeric matrix with no NaN values."""
```

Rules:

- Unknown readers or books in `transform()` must not crash. Use global averages instead.
- Anything computed from `rating` (reader average, book average) must be fitted on train only, and must avoid leaking the row's own rating (use leave-one-out or smoothing). The features team documents the method in `features/README.md`.
- The fitted pipeline is saved as `features/preprocessor.joblib` with `joblib.dump`.

## 4. modeling/train.py

Run with `python modeling/train.py`. It must:

1. Read `data/processed/train.csv` and `test.csv`.
2. Use `build_pipeline()` from `features/pipeline.py`.
3. Train: Ridge (baseline), Random Forest, XGBoost, LightGBM, with tuning on a validation split taken from train.
4. Score every model on `test.csv` with MAE and RMSE.
5. Save the model with the lowest test MAE as **`modeling/best_model.joblib`**.

`best_model.joblib` is a **full scikit-learn Pipeline (preprocessing + regressor)**. It must work like this:

```python
model = joblib.load("modeling/best_model.joblib")
model.predict(df[RAW_COLUMNS])   # -> numpy array of predicted ratings
```

Predictions are clipped to the range 1-5.

## 5. modeling/metrics.json

```json
{
  "seed": 42,
  "n_train": 4781183,
  "n_test": 1195296,
  "best_model": "lightgbm",
  "metrics": {
    "ridge":         {"mae": 0.0, "rmse": 0.0},
    "random_forest": {"mae": 0.0, "rmse": 0.0},
    "xgboost":       {"mae": 0.0, "rmse": 0.0},
    "lightgbm":      {"mae": 0.0, "rmse": 0.0}
  }
}
```

The zeros are placeholders. Real values replace them. Success means the best tree model has a lower `mae` than `ridge`.

## 6. deploy API and UI

`deploy/api.py` (FastAPI), started with `uvicorn deploy.api:app --reload`. It loads `modeling/best_model.joblib`, `modeling/metrics.json` and `data/books_catalog.csv` once at startup.

| Endpoint | Request | Response |
|----------|---------|----------|
| `GET /health` | none | `{"status": "ok"}` |
| `GET /metrics` | none | contents of `metrics.json` |
| `POST /predict` | `{"user_id": int, "book_id": int}` | `{"user_id": int, "book_id": int, "predicted_rating": float}` |
| `POST /recommend` | `{"user_id": int, "n": int}` with `n` from 1 to 50, default 10 | `{"user_id": int, "recommendations": [{"book_id": int, "title": str, "authors": str, "predicted_rating": float}]}` sorted from highest to lowest |

Rules:

- Input is validated with Pydantic models. Bad input returns HTTP 422.
- `/recommend` scores every book in the catalogue the reader has not already rated, and returns the top `n`.
- A reader with no history (cold start) gets the most popular books (highest `ratings_count`), with `predicted_rating` set to the book's `average_rating`.

`deploy/app.py` (Streamlit) only talks to the API with `requests`. It never loads the model itself. The API address is read from the environment variable `API_URL` (default `http://localhost:8000`).

## 7. Change process

1. Find a problem or need a change? Tell the lead, and do not edit this file in your own PR.
2. The lead edits `CONTRACT.md` and merges it into `main`.
3. Every team runs `git pull origin main`, then adapts.
