# Lead notes

The lead owns the repo structure, the root files, PR reviews and integration. `CONTRACT.md` is the single source of truth.

## Status

| Team | Deliverable | Status |
|------|-------------|--------|
| data | `clean.py`, `sample_data.csv`, `books_catalog.csv` | Done |
| features | `features/pipeline.py`, tests | Done and merged |
| features | `features/README.md` (required by the contract) | PR #5 |
| features | `features/preprocessor.joblib` | Not committed (see issue 2) |
| modeling | `train.py`, `best_model.joblib`, `metrics.json` | Done and merged (PR #6) |
| deploy | `api.py`, `app.py` | **Week 1 skeleton only** (see issue 1) |

Real results (test set, 1,195,296 rows):

| Model | MAE | RMSE |
|-------|-----|------|
| Ridge | 0.6718 | 0.8586 |
| Random Forest | 0.6710 | 0.8577 |
| **XGBoost (best)** | **0.6699** | 0.8562 |
| LightGBM | 0.6699 | 0.8561 |
| Always predict the mean | 0.7740 | 0.9903 |

A tree model beats Ridge, so the contract's success rule is met, but only by about 0.002 stars. Reader and book averages carry almost all the signal.

## Open issues

1. **Deploy API is still the dummy.** `POST /predict` always returns `4.0` and `/recommend` only returns the most popular books. The contract needs it to load `modeling/best_model.joblib`, score every unrated book, and fall back to popularity only for readers with no history. This is the main thing left before the final demo.
2. **`.gitignore` typo.** It lists `features/preprocessors.joblib` (with an "s"), so the real file `features/preprocessor.joblib` is not ignored. Decide one way: keep it out of Git (fix the typo; `best_model.joblib` already contains the fitted preprocessing and `train.py` rebuilds it), or commit the 4 MB file because the contract lists it as a deliverable.
3. **Python version.** The contract says Python 3.11, but the saved models were made on Python 3.14. `requirements.txt` has no pinned versions. Saved `.joblib` files can fail to load on other library versions, so Deploy must use the same versions. Fix: after the final training run, pin exact versions (`pip freeze`) in `requirements.txt`.
4. **Missing data guide.** The contract says `data/README.md` lists how to get `train.csv` and `test.csv`, but it does not exist. See "How to rebuild the data" below.

## How to rebuild the data and results

`data/processed/` and `data/raw/` are not in Git (too big). Everyone rebuilds them. Run from the repo root.

1. Download `ratings.csv` and `books.csv` from https://github.com/zygmuntz/goodbooks-10k (the six-million-rating version, not the old Kaggle copy) into `data/raw/`.
2. `python data/clean.py` makes `train.csv` and `test.csv`. Check for 4,781,183 and 1,195,296 rows. The split uses seed 42, so everyone gets identical files.
3. `python -m modeling.train` trains all models and writes `modeling/best_model.joblib` and `modeling/metrics.json` (about 4 minutes).
4. `python lead/check_integration.py` checks every team's output against the contract.

Quick test without the big files: `python -m modeling.train --sample`.

## Review checklist for pull requests

- Only files inside the team's own folder changed.
- No big data files or secrets committed (`data/raw`, `data/processed`).
- The author ran the tests (`python -m pytest features -q`) or `python lead/check_integration.py`.
- Any change to `CONTRACT.md` goes through the lead, not through a team PR.