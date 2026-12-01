"""Deploy team, week 1: API skeleton that returns dummy values.
Follows CONTRACT.md section 6. Run from the repo root:
    uvicorn deploy.api:app --reload
"""
import json
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Book Recommendation API")

CATALOG = pd.read_csv(Path("data/books_catalog.csv"))
METRICS_PATH = Path("modeling/metrics.json")


class PredictRequest(BaseModel):
    user_id: int
    book_id: int


class RecommendRequest(BaseModel):
    user_id: int
    n: int = Field(default=10, ge=1, le=50)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return {"note": "metrics.json not available yet (dummy mode)"}


@app.post("/predict")
def predict(req: PredictRequest):
    # DUMMY value. Week 3: replace with best_model.joblib
    return {"user_id": req.user_id, "book_id": req.book_id, "predicted_rating": 4.0}


@app.post("/recommend")
def recommend(req: RecommendRequest):
    # DUMMY: most popular books. Week 3: score books with best_model.joblib
    top = CATALOG.sort_values("ratings_count", ascending=False).head(req.n)
    recs = [
        {
            "book_id": int(r.book_id),
            "title": str(r.title),
            "authors": str(r.authors),
            "predicted_rating": float(r.average_rating),
        }
        for r in top.itertuples()
    ]
    return {"user_id": req.user_id, "recommendations": recs}
