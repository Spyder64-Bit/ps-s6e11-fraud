import numpy as np
import pandas as pd

from fraud.blend import fit_weights, to_rank
from fraud.features import digits, orig_te, split_digits, split_keys, te, with_steps


def test_split_digits_exact_on_float_noise():
    X = pd.DataFrame({"amount_usd": [61.16, 24.03, 6.0, 0.29]})
    out = split_digits(X, ["amount_usd"])
    assert out["amount_usd__int"].tolist() == [61, 24, 6, 0]
    assert out["amount_usd__dec"].tolist() == [16, 3, 0, 29]  # 0.29 * 100 = 28.999... in floating point


def test_split_keys_digit_views():
    out = split_keys(pd.DataFrame({"a": [1234.56, 0.29, 7.0, 52.05]}), ["a"])
    assert out["a__cent"].tolist() == [56, 29, 0, 5]
    assert out["a__integer"].tolist() == [1234, 0, 7, 52]
    assert out["a__tens"].tolist() == [123, 0, 0, 5]
    assert out["a__tenths"].tolist() == [12345, 2, 70, 520]
    assert out["a__leading1"].tolist() == [1, 0, 7, 5]
    assert out["a__leading2"].tolist() == [12, 0, 7, 52]
    assert out["a__length"].tolist() == [4, 1, 1, 2]


def test_target_encoding_never_uses_validation_labels():
    rng = np.random.default_rng(0)
    X_tr = pd.DataFrame({"v": rng.integers(0, 5, 400)})
    y_tr = pd.Series(rng.integers(0, 2, 400))
    X_va = pd.DataFrame({"v": [0, 1, 2]})
    step = te(["v"])
    _, va_a, _ = step(X_tr, y_tr, X_va, X_va)
    _, va_b, _ = step(X_tr, y_tr, X_va, X_va)
    # Validation encodings depend only on training data, so they are deterministic
    # and identical however the validation labels would be.
    pd.testing.assert_frame_equal(va_a, va_b)
    assert "v__te" in va_a.columns


def test_target_encoding_training_rows_are_cross_fitted():
    # A value seen once in training: a plain (non-cross-fitted) encoding would
    # reproduce that row's own label; cross-fitting must not.
    X_tr = pd.DataFrame({"v": ["unique"] + ["common"] * 199})
    y_tr = pd.Series([1] + [0] * 199)
    tr, _, _ = te(["v"])(X_tr, y_tr, X_tr.head(1), X_tr.head(1))
    assert tr.loc[0, "v__te"] < 0.5


def test_orig_te_maps_values_and_falls_back_to_prior():
    X_orig = pd.DataFrame({"v": [1, 1, 2, 2]})
    y_orig = pd.Series([1, 1, 0, 0])
    step = orig_te(X_orig, y_orig, cols=["v"], smoothing=0.0)
    X = pd.DataFrame({"v": [1, 2, 3]})
    _, out, _ = step(X, None, X, X)
    assert out["v__orig_rate"].tolist() == [1.0, 0.0, 0.5]
    assert out["v__orig_n"].tolist() == [2, 2, 0]


def test_with_steps_applies_features_before_model():
    seen = {}

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        seen["cols"] = list(X_tr.columns)
        return np.zeros(len(X_va)), np.zeros(len(X_te))

    X = pd.DataFrame({"amount_usd": [1.5, 2.25]})
    with_steps(fit_predict, [digits(["amount_usd"])])(X, None, X, None, X)
    assert seen["cols"] == ["amount_usd", "amount_usd__int", "amount_usd__dec"]


def test_blend_weights_are_a_simplex_and_prefer_the_better_model():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    good = y + rng.normal(0, 0.5, 2000)
    bad = rng.normal(0, 1, 2000)
    w = fit_weights(np.column_stack([to_rank(good), to_rank(bad)]), y)
    assert np.isclose(w.sum(), 1) and (w >= 0).all()
    assert w[0] > w[1]


def test_value_cats_codes_mean_the_same_value_in_every_frame():
    from fraud.data import BOOLEAN
    from fraud.features import NUMERIC, value_cats

    rng = np.random.default_rng(0)

    def frame(n):
        X = pd.DataFrame({c: rng.integers(0, 50, n) + rng.integers(0, 100, n) / 100 for c in NUMERIC})
        X["merchant_category"] = rng.choice(["a", "b"], n)
        X["card_type"] = rng.choice(["v", "m"], n)
        for c in BOOLEAN:
            X[c] = rng.integers(0, 2, n).astype("int8")
        return X

    X_tr, X_va = frame(300), frame(40)
    step = value_cats([X_tr, X_va])
    tr, va, _ = step(X_tr, pd.Series(rng.integers(0, 2, 300)), X_va, X_va)
    col = "amount_usd__icat"
    # Same category list everywhere, so pandas codes line up across frames.
    assert list(tr[col].cat.categories) == list(va[col].cat.categories)
    by_code = dict(zip(tr[col].cat.codes, np.floor(X_tr["amount_usd"]), strict=True))
    assert all(by_code.get(c, v) == v for c, v in zip(va[col].cat.codes, np.floor(X_va["amount_usd"]), strict=True))
