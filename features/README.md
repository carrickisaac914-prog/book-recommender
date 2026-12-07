# Features team

Feature engineering for the Book Recommender. Follows `CONTRACT.md` section 3.

| File | What it is |
|------|------------|
| `pipeline.py` | `RAW_COLUMNS`, `add_features`, `RatingStats`, `build_pipeline` |
| `test_pipeline.py` | Automatic checks (`python -m pytest features -q`) |
| `preprocessor.joblib` | Fitted pipeline, made by `python -m features.pipeline` (see "Saved file") |

## How to use it

Run everything from the repo root.

```python
from features.pipeline import RAW_COLUMNS, build_pipeline

pipe = build_pipeline()                              # unfitted
X_train = pipe.fit_transform(train[RAW_COLUMNS], train["rating"])
X_test = pipe.transform(test[RAW_COLUMNS])           # numeric matrix, 12 columns, no NaN
```

Rules for the modeling team:

- Fit on `train.csv` only. Never fit on `test.csv`.
- For training rows use `fit` / `fit_transform` (or put the pipeline inside a bigger `Pipeline` and call `.fit`). **Do not** do `pipe.fit(train)` and then `pipe.transform(train)`: that second step is not out-of-fold and will leak the rating (see below).
- Output column order is the order of `NUMERIC_FEATURES` in `pipeline.py`.

## The 12 output features

| Group | Features | How they are made |
|-------|----------|-------------------|
| Raw numbers | `original_publication_year`, `average_rating`, `ratings_count` | Passed through. Missing values filled (year 2000, rating 4.0, count 0). |
| Stateless (`add_features`) | `book_age` | 2017 minus publication year, never below 0 |
| | `log_ratings_count` | `log(1 + ratings_count)`, reduces the effect of very popular books |
| | `n_authors` | Number of comma-separated authors |
| | `title_length` | Characters in the title |
| | `is_english` | 1 if `language_code` is `eng`, `en-US`, `en-GB` or `en-CA`, else 0 |
| Learned from ratings (`RatingStats`) | `user_mean`, `book_mean` | Smoothed average rating of the reader / the book |
| | `user_n`, `book_n` | How many training ratings the reader / the book has |

`user_id`, `book_id`, `title`, `authors` and `language_code` are not passed to the model as raw text or ids. Their information is captured by the features above, so no one-hot encoding is needed.

## Methods

**Stateless features.** `add_features` works row by row, does not use `rating`, keeps the same rows in the same order, and does not modify its input.

**Scaling.** The output is not scaled. The planned models (Random Forest, XGBoost, LightGBM) do not need it. The Ridge baseline can add a `StandardScaler` after `build_pipeline()` in the modeling team's code if wanted.

**Smoothing.** `user_mean` and `book_mean` are `(sum of ratings + 5 * global mean) / (count + 5)`. A reader with 1 rating is pulled strongly towards the global mean, so one rating does not give an extreme value.

## Data leakage: how it is prevented

Reader and book averages are computed from `rating`, so they could leak the answer.

1. **Fitted on train only.** `RatingStats.fit` only ever sees the data given to `fit`.
2. **Out-of-fold for training rows.** When training, the rows are split into 5 folds (seed 42). A row's `user_mean` / `book_mean` come from the other 4 folds, so its own rating is never included. Plain leave-one-out was not used because tree models can recover the rating from it.
3. **Counts** (`user_n`, `book_n`) do not depend on the rating, so they use all training rows.
4. **New data** (test set, API) uses averages from all training rows.

Check (on `data/sample_data.csv`): correlation of `user_mean` with `rating` is 0.06 on train rows (out-of-fold) and 0.04 on unseen rows, so train and test behave alike. A plain `transform` on the training rows would give 0.97, which is why the rule above matters. `test_training_stats_do_not_leak_own_rating` checks this automatically.

## Unknown readers and books

If `user_id` or `book_id` was not in the training data, `transform` does not crash. The average becomes the global mean and the count becomes 0. Missing title, authors, year, rating or count values are also filled, so the output never contains NaN.

## Saved file

```
python -m features.pipeline            # fits on data/processed/train.csv
python -m features.pipeline --sample   # fits on data/sample_data.csv (quick test)
```

Use `python -m`, not `python features/pipeline.py`, so the saved file can be loaded anywhere with `import features.pipeline`. The file is made with `joblib.dump` as required by the contract. It stores every reader's and book's totals, so it grows with the data. If it is too large for Git, share it by Drive link like the data files.

## Tests

```
python -m pytest features -q
```

Checks: output shape, no NaN, unknown reader/book, no leakage, rows kept in order.