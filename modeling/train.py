"""Modeling team: train, tune and compare the models (follows CONTRACT.md section 4-5).

Run from the repo root:
    python -m modeling.train                # real data, 1,000,000 training rows per model
    python -m modeling.train --rows 0       # use ALL 4.8M training rows (slow)
    python -m modeling.train --sample       # quick test on data/sample_data.csv

Writes: modeling/best_model.joblib, modeling/metrics.json, features/preprocessor.joblib
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from features.pipeline import RAW_COLUMNS, build_pipeline
from modeling.models import ClippedRegressor

SEED = 42


def score(y_true, pred):
    return {"mae": float(mean_absolute_error(y_true, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, pred)))}


def best_of(name, candidates, X_val, y_val):
    """candidates: list of (label, fitted_model). Returns the one with lowest validation MAE."""
    best = None
    for label, model in candidates:
        mae = mean_absolute_error(y_val, np.clip(model.predict(X_val), 1, 5))
        print(f"   {name} {label}: validation MAE {mae:.4f}")
        if best is None or mae < best[0]:
            best = (mae, model)
    return best[1]


def tune_ridge(Xf, yf, Xv, yv):
    cands = [(f"alpha={a}", make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(Xf, yf))
             for a in (0.1, 1, 10, 100)]
    return best_of("ridge", cands, Xv, yv)


def tune_random_forest(Xf, yf, Xv, yv, rf_rows):
    n = min(len(Xf), rf_rows)  # forests are slow, so use a smaller slice
    cands = []
    for depth in (10, 16):
        rf = RandomForestRegressor(n_estimators=100, max_depth=depth, min_samples_leaf=20,
                                   n_jobs=-1, random_state=SEED).fit(Xf[:n], yf[:n])
        cands.append((f"max_depth={depth}", rf))
    return best_of("random_forest", cands, Xv, yv)


def tune_xgboost(Xf, yf, Xv, yv):
    from xgboost import XGBRegressor
    cands = []
    for depth in (6, 8):
        m = XGBRegressor(n_estimators=1000, learning_rate=0.1, max_depth=depth,
                         tree_method="hist", early_stopping_rounds=30,
                         n_jobs=-1, random_state=SEED)
        m.fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
        cands.append((f"max_depth={depth}", m))
    return best_of("xgboost", cands, Xv, yv)


def tune_lightgbm(Xf, yf, Xv, yv):
    import lightgbm as lgb
    cands = []
    for leaves in (31, 127):
        m = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.1, num_leaves=leaves,
                              n_jobs=-1, random_state=SEED, verbose=-1)
        m.fit(Xf, yf, eval_set=[(Xv, yv)],
              callbacks=[lgb.early_stopping(30, verbose=False)])
        cands.append((f"num_leaves={leaves}", m))
    return best_of("lightgbm", cands, Xv, yv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true", help="quick test on data/sample_data.csv")
    ap.add_argument("--rows", type=int, default=1_000_000,
                    help="training rows per model (0 = all)")
    ap.add_argument("--rf-rows", type=int, default=300_000, help="rows for the random forest")
    args = ap.parse_args()

    t0 = time.time()
    if args.sample:
        df = pd.read_csv("data/sample_data.csv")
        train, test = train_test_split(df, test_size=0.2, random_state=SEED)
    else:
        train = pd.read_csv("data/processed/train.csv")
        test = pd.read_csv("data/processed/test.csv")
    print(f"train {len(train):,} rows, test {len(test):,} rows")

    # 1) feature pipeline: reader/book averages learned from ALL training rows
    pre = build_pipeline()
    X_train = pre.fit_transform(train[RAW_COLUMNS], train["rating"])
    X_test = pre.transform(test[RAW_COLUMNS])
    y_train, y_test = train["rating"].to_numpy(float), test["rating"].to_numpy(float)
    Path("features").mkdir(exist_ok=True)
    joblib.dump(pre, "features/preprocessor.joblib")
    print(f"features ready: {X_train.shape[1]} columns ({time.time() - t0:.0f}s)")

    # 2) choose the training rows and hold out a validation slice for tuning
    n_use = len(X_train) if args.rows == 0 else min(args.rows, len(X_train))
    idx = np.random.default_rng(SEED).permutation(len(X_train))[:n_use]
    Xf, Xv, yf, yv = train_test_split(X_train[idx], y_train[idx], test_size=0.15,
                                      random_state=SEED)
    print(f"tuning on {len(Xf):,} rows, validating on {len(Xv):,}")

    # 3) train and tune each model
    tuners = {
        "ridge": lambda: tune_ridge(Xf, yf, Xv, yv),
        "random_forest": lambda: tune_random_forest(Xf, yf, Xv, yv, args.rf_rows),
        "xgboost": lambda: tune_xgboost(Xf, yf, Xv, yv),
        "lightgbm": lambda: tune_lightgbm(Xf, yf, Xv, yv),
    }
    metrics, fitted = {}, {}
    for name, tune in tuners.items():
        print(f"\n== {name} ==")
        try:
            model = ClippedRegressor(tune())
        except ImportError as e:
            print(f"   SKIPPED ({e}). Install it with pip, or ask the lead.")
            continue
        metrics[name] = score(y_test, model.predict(X_test))
        fitted[name] = model
        print(f"   TEST  MAE {metrics[name]['mae']:.4f}  RMSE {metrics[name]['rmse']:.4f}")

    # 4) save the best model (lowest test MAE) as a full pipeline: raw columns in, rating out
    best = min(metrics, key=lambda k: metrics[k]["mae"])
    full = Pipeline(pre.steps + [("model", fitted[best])])
    sanity = full.predict(test[RAW_COLUMNS].head(200))
    assert np.allclose(sanity, fitted[best].predict(X_test[:200])), "pipeline mismatch"
    joblib.dump(full, "modeling/best_model.joblib", compress=3)

    baseline = np.full(len(y_test), y_train.mean())
    out = {"seed": SEED, "n_train": int(len(train)), "n_test": int(len(test)),
           "train_rows_used_per_model": int(len(Xf)), "best_model": best,
           "metrics": metrics, "mean_baseline": score(y_test, baseline)}
    Path("modeling/metrics.json").write_text(json.dumps(out, indent=2))

    print(f"\nBEST: {best}  (MAE {metrics[best]['mae']:.4f}, "
          f"always-predict-the-mean MAE {out['mean_baseline']['mae']:.4f})")
    if "ridge" in metrics and best != "ridge":
        print(f"Success check: {best} beats the Ridge baseline on MAE: "
              f"{metrics[best]['mae'] < metrics['ridge']['mae']}")
    print(f"saved modeling/best_model.joblib and modeling/metrics.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()