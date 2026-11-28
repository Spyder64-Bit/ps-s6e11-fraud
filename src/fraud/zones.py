"""Zero-fraud zones: send rows from regions with no fraud at all to the bottom.

The generator never produced a fraud with ``merchant_risk_score`` below 13.1
(the original dataset has three), and none with every risk flag clear, low
velocity and merchant risk below about 35. The models already rank these rows
low but not lowest: a few frauds elsewhere score lower still. Moving the zone
below everything else repairs exactly those pairs, as long as the zone really
holds no fraud.

Each zone's edge is the lowest ``merchant_risk_score`` of a fraud inside the
zone's other conditions, so the zone is "strictly below every fraud seen".
The OOF predictions are cross-validated: the edges for each fold come from the
other four, and a zone that caught a held-out fraud would cost AUC there. The
test predictions use edges from all training rows. The zone ideas come from
public notebooks (daoviet, Weni Mohamed); the edges are refitted here.

A clean held-out fold does not make a zone safe. Searching ~50 zones of the same
kind ("below the lowest fraud", per column and per category value) found most of
them catching a held-out fraud, and with *n* training frauds in a zone's
condition a new fraud falls below all of them with probability up to 1/(n+1).
So a zone needs evidence of a real floor. ``low_merchant_risk`` has it: the
original data has 0.9% of its frauds below 13.1, a faithful copy would give
~100 of our 11,700 frauds there, and there are none. ``clear_low_velocity``
rests on 15 frauds only, its shape was found on all labels, and a wrong zone
would cost ~7x what it gains, so it is off by default.

Usage::

    python -m fraud.zones blend_v7_full --name blend_v9_full
    python -m fraud.zones blend_v7_full --name blend_v8_full --zones low_merchant_risk clear_low_velocity
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from fraud.blend import to_rank
from fraud.cv import OOF_DIR, folds, load_oof
from fraud.data import BOOLEAN, load


def _all_clear(X: pd.DataFrame) -> np.ndarray:
    return ((X["cvv_retry_count"] == 0) & (X["prior_disputes"] == 0) & (X[BOOLEAN].sum(axis=1) == 0)).to_numpy()


# name -> extra condition on top of "merchant_risk_score below the edge"
ZONES = {
    "low_merchant_risk": lambda X: np.ones(len(X), dtype=bool),
    "clear_low_velocity": lambda X: _all_clear(X) & (X["velocity_score"] <= 4.1).to_numpy(),
}


DEFAULT = ["low_merchant_risk"]


def fit_edges(X: pd.DataFrame, y: np.ndarray, zones: list[str] | None = None) -> dict[str, float]:
    mrs = X["merchant_risk_score"].to_numpy()
    edges = {}
    for name in zones or DEFAULT:
        cond = ZONES[name]
        frauds = mrs[cond(X) & (y == 1)]
        edges[name] = float(frauds.min()) if len(frauds) else np.inf
    return edges


def in_zone(X: pd.DataFrame, edges: dict[str, float]) -> np.ndarray:
    mrs = X["merchant_risk_score"].to_numpy()
    return np.any([ZONES[n](X) & (mrs < e) for n, e in edges.items()], axis=0)


def demote(pred: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """Ranks in [0, 1] with every zone row below every other row (order inside kept)."""
    r = to_rank(pred)
    return np.where(zone, r - 1.0, r)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("blend", help="saved predictions in oof/ to post-process")
    parser.add_argument("--name", required=True, help="name to save the result under in oof/")
    parser.add_argument("--zones", nargs="+", choices=list(ZONES), default=DEFAULT, help="zones to apply")
    args = parser.parse_args()

    X, y, X_test, *_ = load()
    y = y.to_numpy()
    oof, test = load_oof(args.blend)
    pooled = np.zeros(len(y))  # each fold's rows ranked within the fold, its zone rows at the bottom
    for k, (tr, va) in enumerate(folds(y)):
        edges = fit_edges(X.iloc[tr], y[tr], args.zones)
        zone = in_zone(X.iloc[va], edges)
        pooled[va] = demote(oof[va], zone)
        before, after = roc_auc_score(y[va], oof[va]), roc_auc_score(y[va], pooled[va])
        print(f"  fold {k}: edges {edges}, {zone.sum()} rows, {y[va][zone].sum()} frauds, AUC {after - before:+.6f}")
    print(f"  OOF AUC {roc_auc_score(y, oof):.5f} -> {roc_auc_score(y, pooled):.5f} (edges from other folds)")

    edges = fit_edges(X, y, args.zones)
    zone = in_zone(X_test, edges)
    print(f"  test: edges {edges}, {zone.sum()} rows sent to the bottom")
    np.savez_compressed(OOF_DIR / f"{args.name}.npz", oof=pooled, test=demote(test, zone))
    print(f"Saved oof/{args.name}.npz")


if __name__ == "__main__":
    main()
