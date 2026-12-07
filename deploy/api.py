"""Deploy team: FastAPI backend (follows CONTRACT.md section 6).
<<<<<<< Updated upstream
Run from the repo root:
    uvicorn deploy.api:app --reload
Loads modeling/best_model.joblib, modeling/metrics.json and data/books_catalog.csv once at startup.
=======
Run from the repo root:  python -m uvicorn deploy.api:app --reload
>>>>>>> Stashed changes
"""
import json

<<<<<<< Updated upstream
from fastapi import FastAPI
from pydantic import BaseModel, Field

from deploy.service import METRICS_PATH, Recommender

app = FastAPI(title="Book Recommendation API")
recommender = Recommender()  # loads the model and data once
=======
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from deploy.recommender import Recommender

app = FastAPI(title="Book Recommendation API")
print("Loading model and reader history (can take a few seconds)...")
REC = Recommender()
print("Model loaded." if REC.model_loaded else "WARNING: no best_model.joblib, running in DUMMY mode.")
METRICS_PATH = Path("modeling/metrics.json")
>>>>>>> Stashed changes


class PredictRequest(BaseModel):
    user_id: int
    book_id: int


class RecommendRequest(BaseModel):
    user_id: int
    n: int = Field(default=10, ge=1, le=50)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": REC.model_loaded}


@app.get("/metrics")
def metrics():
<<<<<<< Updated upstream
    return json.loads(METRICS_PATH.read_text())
=======
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return {"note": "metrics.json not available yet"}
>>>>>>> Stashed changes


@app.post("/predict")
def predict(req: PredictRequest):
<<<<<<< Updated upstream
    rating = recommender.predict(req.user_id, req.book_id)
=======
    rating = REC.predict(req.user_id, req.book_id)
    if rating is None:
        raise HTTPException(status_code=404, detail="book_id not found in the catalogue")
>>>>>>> Stashed changes
    return {"user_id": req.user_id, "book_id": req.book_id, "predicted_rating": rating}


@app.post("/recommend")
def recommend(req: RecommendRequest):
<<<<<<< Updated upstream
    return {"user_id": req.user_id, "recommendations": recommender.recommend(req.user_id, req.n)}
=======
    return {"user_id": req.user_id, "recommendations": REC.recommend(req.user_id, req.n)}
>>>>>>> Stashed changes
