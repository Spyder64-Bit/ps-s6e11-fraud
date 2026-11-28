"""Feature steps, applied inside each CV fold.

The competition data was synthesised from the original dataset, and almost
every numeric value in it is copied from the original's set of values. So a
value such as ``velocity_score == 33.4`` behaves like a *category* with its
own fraud history, which a tree splitting on thresholds cannot see directly.
The steps below expose that history:

* ``orig_te``: fraud rate of each value in the **original** data (smoothed),
  plus how often it occurs there. Uses only the original's labels, which are
  a separate dataset, so it cannot leak competition labels.
* ``freq``: how often each value occurs across train + test + original.
  Label-free.
* ``digits``: split each decimal number into its integer part and its last
  two decimal digits. The synthetic generator left fingerprints in the
  decimals (e.g. amounts ending in .03 or .49 are fraud more often), which a
  threshold split on the whole number cannot isolate. Label-free; the parts
  are then target-encoded by ``te``.
* ``te``: target encoding of each numeric value on the **competition**
  training fold, via scikit-learn's ``TargetEncoder``. Its ``fit_transform``
  cross-fits internally, so no training row ever sees its own label; the
  validation and test folds are encoded with statistics from the training
  fold only.

A step is a callable ``(X_tr, y_tr, X_va, X_te) -> (X_tr, X_va, X_te)``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.preprocessing import TargetEncoder

from fraud.data import BOOLEAN, CATEGORICAL

NUMERIC = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "time_of_day_hour",
    "day_of_week",
    "merchant_risk_score",
    "prior_disputes",
]
# Numeric columns with enough distinct values that "value as category" adds
# information beyond what threshold splits already capture.
HIGH_CARD = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]

DECIMAL = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]

Step = Callable[[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]


def _key(s: pd.Series) -> pd.Series:
    """A hashable, exact representation of each value (categoricals as strings)."""
    return s.astype(str) if isinstance(s.dtype, pd.CategoricalDtype) else s


def orig_te(X_orig: pd.DataFrame, y_orig: pd.Series, cols: list[str] | None = None, smoothing: float = 20.0) -> Step:
    cols = cols or NUMERIC + CATEGORICAL + BOOLEAN
    prior = float(y_orig.mean())
    tables = {}
    for c in cols:
        g = pd.DataFrame({"k": _key(X_orig[c]).to_numpy(), "y": y_orig.to_numpy()}).groupby("k")["y"]
        stats = g.agg(["sum", "size"])
        tables[c] = ((stats["sum"] + prior * smoothing) / (stats["size"] + smoothing), stats["size"])

    def add(X: pd.DataFrame) -> pd.DataFrame:
        new = {}
        for c, (rate, count) in tables.items():
            k = _key(X[c])
            new[f"{c}__orig_rate"] = k.map(rate).astype(float).fillna(prior).to_numpy()
            new[f"{c}__orig_n"] = k.map(count).astype(float).fillna(0).to_numpy()
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)

    return lambda X_tr, y_tr, X_va, X_te: (add(X_tr), add(X_va), add(X_te))


def freq(frames: list[pd.DataFrame], cols: list[str] | None = None) -> Step:
    cols = cols or HIGH_CARD
    counts = {c: pd.concat([_key(f[c]) for f in frames]).value_counts() for c in cols}

    def add(X: pd.DataFrame) -> pd.DataFrame:
        new = {f"{c}__freq": _key(X[c]).map(counts[c]).astype(float).fillna(0).to_numpy() for c in cols}
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)

    return lambda X_tr, y_tr, X_va, X_te: (add(X_tr), add(X_va), add(X_te))


def split_digits(X: pd.DataFrame, cols: list[str] | None = None, fine: bool = False) -> pd.DataFrame:
    """Integer part and the two decimal digits (``__dec``); with ``fine`` also each digit alone."""
    cols = cols or DECIMAL
    new = {}
    for c in cols:
        cents = (X[c] * 100).round().astype("int64")
        new[f"{c}__int"] = cents // 100
        new[f"{c}__dec"] = cents % 100
        if fine:
            new[f"{c}__d1"] = (cents // 10) % 10
            new[f"{c}__d2"] = cents % 10
    return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)


def digits(cols: list[str] | None = None, fine: bool = False) -> Step:
    return lambda X_tr, y_tr, X_va, X_te: tuple(split_digits(X, cols, fine) for X in (X_tr, X_va, X_te))


DIGIT_TE = HIGH_CARD + [f"{c}__{p}" for c in DECIMAL for p in ("int", "dec")]
ALL_TE = list(dict.fromkeys(NUMERIC + DIGIT_TE))
FINE_TE = ALL_TE + [f"{c}__{p}" for c in DECIMAL for p in ("d1", "d2")]


def digit_freq(frames: list[pd.DataFrame], cols: list[str] | None = None) -> Step:
    """How often each value and each digit part occurs across train + test + original (label-free)."""
    cols = cols or ALL_TE
    split = [split_digits(f) for f in frames]
    counts = {c: pd.concat([f[c] for f in split]).value_counts() for c in cols}

    def add(X: pd.DataFrame) -> pd.DataFrame:
        new = {f"{c}__n": X[c].map(counts[c]).astype(float).fillna(0).to_numpy() for c in cols}
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)

    return lambda X_tr, y_tr, X_va, X_te: (add(X_tr), add(X_va), add(X_te))


PAIR_BASE = [
    "auth_method",
    "cvv_retry_count",
    "channel",
    "merchant_category",
    "device_type",
    "card_type",
    "prior_disputes",
    "txn_count_last_24h",
]


def pairs(base: list[str] | None = None) -> Step:
    """Add one combined column per pair of low-cardinality features (to be target-encoded)."""
    from itertools import combinations

    base = base or PAIR_BASE
    combos = list(combinations(base, 2))

    def add(X: pd.DataFrame) -> pd.DataFrame:
        new = {f"{a}*{b}": X[a].astype(str) + "|" + X[b].astype(str) for a, b in combos}
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)

    def step(X_tr, y_tr, X_va, X_te):
        return add(X_tr), add(X_va), add(X_te)

    step.columns = [f"{a}*{b}" for a, b in combos]
    return step


KEY_PARTS = ["cent", "integer", "tens", "tenths", "leading1", "leading2", "length"]
KEYS = [f"{c}__{p}" for c in DECIMAL for p in KEY_PARTS]


def split_keys(X: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Seven digit views of each decimal number (label-free), e.g. for 1234.56:
    cent 56, integer 1234, tens 123 (integer without its last digit), tenths 12345
    (value to one decimal, times 10), leading1 1, leading2 12, length 4 (integer digits).

    The generator treats these views differently from the value as a whole:
    fraud rates differ by last digits and by the size of the number.
    """
    cols = cols or DECIMAL
    new = {}
    for c in cols:
        cents = (X[c].to_numpy() * 100).round().astype("int64")
        integer = cents // 100
        length = np.where(integer > 0, np.floor(np.log10(np.maximum(integer, 1))).astype("int64") + 1, 1)
        leading1 = np.where(integer > 0, integer // 10 ** (length - 1), 0)
        leading2 = np.where(length >= 2, integer // 10 ** np.maximum(length - 2, 0), leading1)
        views = [cents % 100, integer, cents // 1000, cents // 10, leading1, leading2, length]
        for part, v in zip(KEY_PARTS, views, strict=True):
            new[f"{c}__{part}"] = v
    return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)


def keys() -> Step:
    return lambda X_tr, y_tr, X_va, X_te: tuple(split_keys(X) for X in (X_tr, X_va, X_te))


def drop(cols: list[str]) -> Step:
    """Remove helper columns once they have been encoded."""
    return lambda X_tr, y_tr, X_va, X_te: tuple(X.drop(columns=cols) for X in (X_tr, X_va, X_te))


def te(cols: list[str] | None = None, seed: int = 42, smooth: float | str = "auto") -> Step:
    """Target-encode ``cols`` as categories. Columns missing from the frame are skipped."""

    def step(X_tr, y_tr, X_va, X_te):
        cols_ = [c for c in (cols or HIGH_CARD) if c in X_tr.columns]
        enc = TargetEncoder(target_type="binary", smooth=smooth, cv=5, shuffle=True, random_state=seed)
        as_str = lambda X: X[cols_].astype(str)  # noqa: E731 - values as categories
        names = [f"{c}__te" for c in cols_]
        tr = pd.DataFrame(enc.fit_transform(as_str(X_tr), y_tr), columns=names, index=X_tr.index)
        va = pd.DataFrame(enc.transform(as_str(X_va)), columns=names, index=X_va.index)
        tt = pd.DataFrame(enc.transform(as_str(X_te)), columns=names, index=X_te.index)
        return pd.concat([X_tr, tr], axis=1), pd.concat([X_va, va], axis=1), pd.concat([X_te, tt], axis=1)

    return step


def with_steps(fit_predict, steps: list[Step]):
    """Wrap a model's ``fit_predict`` so the feature steps run first, inside the fold."""

    def wrapped(X_tr, y_tr, X_va, y_va, X_te):
        for step in steps:
            X_tr, X_va, X_te = step(X_tr, y_tr, X_va, X_te)
        return fit_predict(X_tr, y_tr, X_va, y_va, X_te)

    return wrapped


# yekenot's RealMLP inputs ("PS|S6|E11: RealMLP · PyTabKit" on Kaggle): each value
# as a category the network learns an embedding for, instead of its encoded rate.
VALUE_CAT_DECIMALS = ["amount_usd", "hours_since_last_txn", "velocity_score", "distance_from_home_km"]
VALUE_CAT_BINS = [("merchant_risk_score", 7), ("hours_since_last_txn", 500), ("hours_since_last_txn", 1000)]
VALUE_CAT_CROSSES = [("merchant_category", "card_type", "txn_count_last_24h"), ("merchant_category", "customer_age")]
VALUE_CAT_TE = ["*".join(c) for c in VALUE_CAT_CROSSES] + ["hours_since_last_txn"]


def value_cats(frames: list[pd.DataFrame], digit_keys: bool = False) -> Step:
    """Label-free categorical views for a neural network: the integer part of every
    numeric column, the cents of four decimal columns, quantile bins of two columns
    and two crosses of categories. Category codes come from ``frames`` (train + test),
    quantile edges from the training fold. The flags become categories too.
    With ``digit_keys`` the digit keys of :func:`split_keys` are added as categories."""
    from sklearn.preprocessing import KBinsDiscretizer

    def views(X: pd.DataFrame) -> dict[str, pd.Series]:
        out = {f"{c}__icat": np.floor(X[c]) for c in NUMERIC}
        out |= {f"{c}__ccat": (X[c] % 1).round(2) for c in VALUE_CAT_DECIMALS}
        if digit_keys:
            k = split_keys(X)
            out |= {f"{c}__kcat": k[c] for c in KEYS if c.split("__")[1] not in ("cent", "integer")}
        for cols in VALUE_CAT_CROSSES:
            s = X[cols[0]].astype(str)
            for c in cols[1:]:
                s = s + "_" + X[c].astype(str)
            out["*".join(cols)] = s
        return out

    vocab = {}
    for name, parts in zip(views(frames[0]), zip(*(views(f).values() for f in frames), strict=True), strict=True):
        vocab[name] = pd.Index(pd.unique(pd.concat(parts, ignore_index=True)))

    def step(X_tr, y_tr, X_va, X_te):
        bins = [
            (c, n, KBinsDiscretizer(n_bins=n, encode="ordinal", strategy="quantile", subsample=None).fit(X_tr[[c]]))
            for c, n in VALUE_CAT_BINS
        ]

        # Every frame gets the same category list, so a code means the same value in
        # the training, validation and test frames.
        def cat(codes, n: int) -> pd.Categorical:
            return pd.Categorical(codes, categories=range(n))

        def add(X: pd.DataFrame) -> pd.DataFrame:
            new = {name: cat(vocab[name].get_indexer(v), len(vocab[name])) for name, v in views(X).items()}
            new |= {f"{c}__q{n}": cat(kb.transform(X[[c]]).ravel().astype("int64"), n) for c, n, kb in bins}
            new |= {c: cat(X[c].astype("int64"), 2) for c in BOOLEAN}
            new = pd.DataFrame(new, index=X.index)
            return pd.concat([X.drop(columns=BOOLEAN), new], axis=1)

        return add(X_tr), add(X_va), add(X_te)

    return step


def crosses() -> Step:
    """The value-category network's two crosses as string columns (label-free), for
    the key GLM to one-hot and for :func:`te` to encode."""

    def add(X: pd.DataFrame) -> pd.DataFrame:
        new = {}
        for cols in VALUE_CAT_CROSSES:
            s = X[cols[0]].astype(str)
            for c in cols[1:]:
                s = s + "_" + X[c].astype(str)
            new["*".join(cols)] = s
        return X.assign(**new)

    return lambda X_tr, y_tr, X_va, X_te: tuple(add(X) for X in (X_tr, X_va, X_te))
