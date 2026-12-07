"""Lead: checks that every team's output matches CONTRACT.md.

Run from the repo root:   python lead/check_integration.py
Needs the packages in requirements.txt (xgboost/lightgbm are needed to load the saved model).
Prints PASS / FAIL / WARN for each check. Exit code 1 if any check FAILS.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")  # so "features" and "modeling" can be imported from the repo root

import numpy as np
import pandas as pd

RESULTS = []


def report(status, name, detail=""):
    RESULTS.append(status)
    print(f"[{status}] {name}" + (f" - {detail}" if detail else ""))


def check(name, fn):
    """Run fn(); it returns an optional detail string, or raises on failure."""
    try:
        report("PASS", name, fn() or "")
    except AssertionError as e:
        report("FAIL", name, str(e))
    except Exception as e:  # noqa: BLE001 - we want to report any problem
        report("FAIL", name, f"{type(e).__name__}: {e}")


CONTRACT_RAW = ["user_id", "book_id", "title", "authors", "original_publication_year",
                "average_rating", "ratings_count", "language_code"]
MODELS = ["ridge", "random_forest", "xgboost", "lightgbm"]


# ---------------- data ----------------
def data_files():
    s = pd.read_csv("data/sample_data.csv")
    assert list(s.columns) == CONTRACT_RAW[:2] + ["rating"] + CONTRACT_RAW[2:], list(s.columns)
    c = pd.read_csv("data/books_catalog.csv")
    assert list(c.columns) == ["book_id"] + CONTRACT_RAW[2:], list(c.columns)
    assert c["book_id"].is_unique, "duplicate book_id in catalogue"
    return f"sample {len(s)} rows, catalogue {len(c)} books"


# ---------------- features ----------------
def features_contract():
    from features.pipeline import RAW_COLUMNS, add_features, build_pipeline
    assert RAW_COLUMNS == CONTRACT_RAW, RAW_COLUMNS
    df = pd.read_csv("data/sample_data.csv")
    out = add_features(df[RAW_COLUMNS])
    assert len(out) == len(df) and (out["user_id"].to_numpy() == df["user_id"].to_numpy()).all()
    pipe = build_pipeline().fit(df[RAW_COLUMNS], df["rating"])
    X = pipe.transform(df[RAW_COLUMNS])
    assert not np.isnan(X).any(), "NaN in output"
    return f"{X.shape[1]} numeric columns, no NaN"


# ---------------- modeling ----------------
def metrics_file():
    m = json.loads(Path("modeling/metrics.json").read_text())
    for k in ("seed", "n_train", "n_test", "best_model", "metrics"):
        assert k in m, f"missing key {k}"
    assert m["seed"] == 42
    assert (m["n_train"], m["n_test"]) == (4781183, 1195296), (m["n_train"], m["n_test"])
    assert set(MODELS) <= set(m["metrics"]), f"models in file: {list(m['metrics'])}"
    for name in MODELS:
        assert set(m["metrics"][name]) >= {"mae", "rmse"}, name
    best = min(MODELS, key=lambda k: m["metrics"][k]["mae"])
    assert m["best_model"] == best, f"best_model={m['best_model']} but lowest MAE is {best}"
    ridge = m["metrics"]["ridge"]["mae"]
    tree = min(m["metrics"][k]["mae"] for k in ("random_forest", "xgboost", "lightgbm"))
    assert tree < ridge, f"no tree model beats ridge ({tree:.4f} vs {ridge:.4f})"
    return f"best {best}, MAE {m['metrics'][best]['mae']:.4f} (ridge {ridge:.4f})"


def best_model_file():
    import joblib
    from features.pipeline import RAW_COLUMNS
    model = joblib.load("modeling/best_model.joblib")
    df = pd.read_csv("data/sample_data.csv").head(200)
    pred = model.predict(df[RAW_COLUMNS])
    assert len(pred) == 200 and not np.isnan(pred).any()
    assert pred.min() >= 1 and pred.max() <= 5, "predictions outside 1-5"
    row = df[RAW_COLUMNS].head(1).copy()
    row["user_id"], row["book_id"] = -1, -1
    assert not np.isnan(model.predict(row)).any(), "unknown reader/book gives NaN"
    return "raw columns in, ratings 1-5 out, unknown reader/book ok"


# ---------------- deploy ----------------
def api_checks():
    try:
        from fastapi.testclient import TestClient
    except ImportError:
        report("WARN", "API checks skipped", "install fastapi and httpx to run them")
        return
    from deploy.api import app
    c = TestClient(app)
    check("GET /health", lambda: _eq(c.get("/health").json(), {"status": "ok"}))
    check("GET /metrics returns metrics.json",
          lambda: _eq(c.get("/metrics").json(), json.loads(Path("modeling/metrics.json").read_text())))
    check("POST /predict validates input (422 on bad input)",
          lambda: _eq(c.post("/predict", json={"user_id": "x"}).status_code, 422))
    check("POST /recommend validates n (422 for n=0 and n=51)",
          lambda: _eq([c.post("/recommend", json={"user_id": 1, "n": n}).status_code
                       for n in (0, 51)], [422, 422]))

    def recommend_shape():
        r = c.post("/recommend", json={"user_id": 1, "n": 5}).json()
        recs = r["recommendations"]
        assert len(recs) == 5
        ratings = [x["predicted_rating"] for x in recs]
        assert ratings == sorted(ratings, reverse=True), "not sorted high to low"
        assert set(recs[0]) == {"book_id", "title", "authors", "predicted_rating"}

    check("POST /recommend shape and sorting", recommend_shape)

    # is /predict really using the model, or still the Week 1 dummy value?
    a = c.post("/predict", json={"user_id": 1, "book_id": 1}).json()["predicted_rating"]
    b = c.post("/predict", json={"user_id": 2, "book_id": 50}).json()["predicted_rating"]
    if a == b == 4.0:
        report("WARN", "POST /predict looks like the Week 1 dummy",
               "returns 4.0 for different readers/books; it should call best_model.joblib")
    else:
        report("PASS", "POST /predict returns varying values", f"{a:.2f}, {b:.2f}")


def _eq(got, want):
    assert got == want, f"got {got!r}, expected {want!r}"


if __name__ == "__main__":
    check("data files match the contract schema", data_files)
    check("features: RAW_COLUMNS, add_features, build_pipeline", features_contract)
    check("modeling: metrics.json follows the contract", metrics_file)
    check("modeling: best_model.joblib works on raw columns", best_model_file)
    try:
        api_checks()
    except Exception as e:  # noqa: BLE001
        report("FAIL", "deploy API could not be loaded", f"{type(e).__name__}: {e}")
    print(f"\n{RESULTS.count('PASS')} passed, {RESULTS.count('WARN')} warnings, "
          f"{RESULTS.count('FAIL')} failed")
    sys.exit(1 if "FAIL" in RESULTS else 0)