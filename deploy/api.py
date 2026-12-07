"""Deploy team: FastAPI backend (follows CONTRACT.md section 6).
Run from the repo root:
    uvicorn deploy.api:app --reload
Loads modeling/best_model.joblib, modeling/metrics.json and data/books_catalog.csv once at startup.
"""
import json

from fastapi import FastAPI
from pydantic import BaseModel, Field

from deploy.service import METRICS_PATH, Recommender

app = FastAPI(title="Book Recommendation API")
recommender = Recommender()  # loads the model and data once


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
    return json.loads(METRICS_PATH.read_text())


@app.post("/predict")
def predict(req: PredictRequest):
    rating = recommender.predict(req.user_id, req.book_id)
    return {"user_id": req.user_id, "book_id": req.book_id, "predicted_rating": rating}


@app.post("/recommend")
def recommend(req: RecommendRequest):
    return {"user_id": req.user_id, "recommendations": recommender.recommend(req.user_id, req.n)}