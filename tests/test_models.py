import numpy as np
import pandas as pd
import pytest

from fraud import models


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = pd.Series((X["a"] + rng.normal(scale=0.5, size=n) > 0).astype(int))
    return X, y


@pytest.mark.parametrize(
    ("factory", "key"),
    [
        (models.lightgbm, "n_estimators"),
        (models.xgboost, "n_estimators"),
        (models.catboost, "iterations"),
    ],
)
def test_early_stopping_records_rounds_and_fixed_mode_trains_them(factory, key):
    X, y = _data()
    fit_predict, _ = factory(**{key: 300}, learning_rate=0.3)
    va, te = fit_predict(X[:400], y[:400], X[400:], y[400:], X[400:])
    assert len(fit_predict.best_rounds) == 1 and 1 <= fit_predict.best_rounds[0] <= 300
    assert va.shape == te.shape == (200,)

    fixed, _ = factory(fixed=True, **{key: 7}, learning_rate=0.3)
    _, te_fixed = fixed(X, y, X[:5], None, X[400:])  # no validation labels needed
    assert fixed.best_rounds == [] and te_fixed.shape == (200,)
