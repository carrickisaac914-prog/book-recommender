"""Quick checks. Run from the repo root:  python -m pytest features -q"""
import numpy as np
import pandas as pd

from features.pipeline import NUMERIC_FEATURES, RAW_COLUMNS, add_features, build_pipeline


def _data():
    df = pd.read_csv("data/sample_data.csv")
    return df.iloc[:800], df.iloc[800:]


def test_fit_transform_shape_and_no_nan():
    train, test = _data()
    pipe = build_pipeline().fit(train[RAW_COLUMNS], train["rating"])
    for part in (train, test):
        X = pipe.transform(part[RAW_COLUMNS])
        assert X.shape == (len(part), len(NUMERIC_FEATURES))
        assert not np.isnan(X).any()


def test_unknown_user_and_book_do_not_crash():
    train, _ = _data()
    pipe = build_pipeline().fit(train[RAW_COLUMNS], train["rating"])
    row = train[RAW_COLUMNS].iloc[:1].copy()
    row["user_id"], row["book_id"] = -1, -1
    assert not np.isnan(pipe.transform(row)).any()


def test_training_stats_do_not_leak_own_rating():
    train, _ = _data()
    pipe = build_pipeline()
    X_oof = pipe.fit_transform(train[RAW_COLUMNS], train["rating"])  # how training is done
    X_plain = pipe.transform(train[RAW_COLUMNS])                     # NOT out-of-fold
    i = NUMERIC_FEATURES.index("user_mean")
    corr_oof = np.corrcoef(X_oof[:, i], train["rating"])[0, 1]
    corr_plain = np.corrcoef(X_plain[:, i], train["rating"])[0, 1]
    assert corr_oof < 0.5 < corr_plain


def test_add_features_keeps_rows_and_handles_missing():
    train, _ = _data()
    df = train[RAW_COLUMNS].copy()
    df.iloc[0, df.columns.get_loc("original_publication_year")] = np.nan
    df.iloc[1, df.columns.get_loc("title")] = None
    out = add_features(df)
    assert len(out) == len(df) and (out["user_id"].to_numpy() == df["user_id"].to_numpy()).all()
    assert not out[["book_age", "log_ratings_count", "n_authors", "title_length"]].isna().any().any()