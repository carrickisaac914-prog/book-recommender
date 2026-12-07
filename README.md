# Book Recommendation System

A 7-person group project. We use machine learning to predict how much a reader will like a book, then recommend the books with the highest predicted rating.

## 1. Project overview

Readers have too many books to choose from. Given a reader and their past ratings, our system answers one question: **"Which books should this reader read next?"**

How it works:

1. A model predicts the `rating` (1-5 stars) a reader would give each book they have not read yet.
2. The books are ranked by predicted rating.
3. The web app shows the top-N books (default N = 10) for the chosen reader.

## 2. Goal and success metric

Predict `rating` from reader history, book attributes and reader-book interactions.

- **Primary metric: MAE** (average error in stars)
- **Secondary metric: RMSE** (punishes big misses)
- Success = a tuned tree model beats the Ridge baseline on MAE on `test.csv`, and a working web app serves live recommendations.

## 3. Dataset

The data team picks the final dataset in week 1. The plan assumes a public ratings dataset such as **Goodbooks-10k** (Kaggle), which has:

| File | Key columns |
|------|-------------|
| ratings | `user_id`, `book_id`, `rating` |
| books | `book_id`, `title`, `authors`, `original_publication_year`, `average_rating`, `ratings_count`, `language_code` |
| tags | `book_id`, `tag` (genres and shelves) |

Cleaning rules: remove duplicate ratings, fix missing values, drop very sparse readers and books. The train/test split is fixed once and never changed. Exact schemas are in `CONTRACT.md`.

## 4. Example features

| Group | Examples |
|-------|----------|
| Reader | average rating given, number of ratings, favourite genres |
| Book | average rating, popularity (`ratings_count`), publication year, genre tags, author |
| Reader-book | reader's affinity for the book's genres, gap between reader average and book average, title/tag text (TF-IDF) |

The features team builds these in `features/pipeline.py`. Final choices are listed in `CONTRACT.md`.

## 5. What the app does

| Part | Description |
|------|-------------|
| FastAPI backend | Receives a reader and a number N, scores the candidate books with `best_model.joblib`, returns the top-N titles with predicted ratings |
| Streamlit UI | Pick a reader (or enter a few books you liked) and see the ranked recommendations |
| Known limit | A brand-new reader with no ratings falls back to the most popular books (cold start) |

## 6. Teams and folders

| Team | People | Folder | Mission |
|------|--------|--------|---------|
| lead | 1 | `lead/` + root files | repo, PR reviews, integration, deadlines |
| data | 3 | `data/` | pick dataset, clean, EDA, fixed train/test split |
| features | 3 | `features/` | feature engineering pipeline |
| modeling | 3 | `modeling/` | baseline, XGBoost/LightGBM, tuning, evaluation |
| deploy | 3 | `deploy/` | FastAPI backend, Streamlit UI, final presentation |

## 7. The pipeline

```
data -> features -> modeling -> deploy
```

| Team | Receives | Produces |
|------|----------|----------|
| data | raw dataset (Kaggle etc.) | `data/processed/cleaned_data.csv`, `train.csv`, `test.csv` |
| features | `train.csv` (or `data/sample_data.csv` early) | `features/pipeline.py`, `features/preprocessor.joblib` |
| modeling | `train.csv`, `test.csv`, `features/pipeline.py` | `modeling/train.py`, `best_model.joblib`, `metrics.json` |
| deploy | `modeling/best_model.joblib`, `metrics.json` | `deploy/api.py`, `deploy/app.py`, presentation |

Exact schemas, file paths and function signatures are in `CONTRACT.md`. It is the single source of truth.

## 8. Repository layout

```
book-recommender/
├── .github/
├── data/
├── deploy/
├── features/
├── lead/
├── modeling/
├── CONTRACT.md
├── LICENSE
├── README.md
└── requirements.txt
```

## 9. How to use this repo with an AI

1. Open your AI (Claude, ChatGPT, etc.).
2. Paste **this README**, then `CONTRACT.md`, then **your team README** (e.g. `features/README.md`).
3. Say: **"We are the [data / features / modeling / deploy] team."**
4. The AI generates ONLY your team's files, following `CONTRACT.md` exactly. Each team README ends with a ready-made AI PROMPT you can copy.
5. Put the files in your folder, run the test commands the AI gives you, then open a PR.
6. If the AI wants to change the contract, **stop and ask the lead.**

## 10. Git rules

- **Never push directly to `main`.**
- One branch per team: `team/data`, `team/features`, `team/modeling`, `team/deploy`.
- Only edit files inside your own folder.
- Open a Pull Request into `main`. The **lead reviews and merges**.
- Pull the latest `main` before you start each day: `git pull origin main`.
- Setup: `git clone <repo-url>` then `git checkout team/<yourteam>` (lead creates the branches).

```
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 11. Timeline (4 weeks)

| Week | data | features | modeling | deploy |
|------|------|----------|----------|--------|
| 1 | Choose dataset, clean it, map to schema, EDA, make `cleaned_data`/`train`/`test.csv` | Build `add_features` + `build_pipeline` on `sample_data.csv` | Baseline Ridge on `sample_data.csv` | UI wireframe + API skeleton with dummy values |
| 2 | Finish EDA report, fix data issues found | Test on real `train.csv`, save `preprocessor.joblib` | Real baseline + Random Forest on `train.csv` | Pydantic input model, API tested with a dummy model |
| 3 | Support other teams, data questions | Bug fixes, extra features only if lead approves | XGBoost + LightGBM, tuning, `best_model.joblib`, `metrics.json` | Connect real `best_model.joblib` to API and UI |
| 4 | EDA slides | Feature slides | Results slides | Final demo, presentation, rehearsal |


## 12. Results and how to run

Test set: 1,195,296 ratings. Lower is better.

| Model | MAE | RMSE |
|-------|-----|------|
| Ridge (baseline) | 0.6718 | 0.8586 |
| Random Forest | 0.6710 | 0.8577 |
| **XGBoost (best)** | **0.6699** | 0.8562 |
| LightGBM | 0.6699 | 0.8561 |
| Always predict the mean | 0.7740 | 0.9903 |

A tree model beats the Ridge baseline, but only by about 0.002 stars. Most of the signal comes from each reader's and book's average rating. Reader and genre features would be the next improvement.

Run order, from the repo root (see `lead/README.md` for details):

```
python data/clean.py                      # builds data/processed/train.csv and test.csv
python -m modeling.train                  # trains the models
python lead/check_integration.py          # checks every team against CONTRACT.md
python -m uvicorn deploy.api:app          # starts the API on http://localhost:8000
python -m streamlit run deploy/app.py     # starts the web app (API must be running)
```