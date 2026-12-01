"""Quick checks. Run from the repo root:  python -m pytest features -q"""
import numpy as np
import pandas as pd

from features.pipeline import NUMERIC_FEATURES, RAW_COLUMNS, build_pipeline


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
