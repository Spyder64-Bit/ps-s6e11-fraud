"""Blend saved experiments by a weighted average of rank-normalised predictions.

AUC only depends on how rows are ordered, so each model's predictions are
converted to ranks in [0, 1] before averaging; this stops a model with a
wider probability range from dominating.

Weights are non-negative and sum to 1. Because they are tuned on the OOF
predictions, the blend's OOF AUC is optimistic. ``honest_auc`` therefore also
reports a cross-validated score: weights fitted on four folds, scored on the
fifth, using the same folds as every experiment.

Usage::

    python -m fraud.blend lgb_f xgb_f cat_f --name blend_v1
    python -m fraud.blend glm_k glmb_k4 --name my_blend --equal  # save equal weights
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from fraud.cv import OOF_DIR, folds, load_oof
from fraud.data import load


def to_rank(p: np.ndarray) -> np.ndarray:
    return rankdata(p) / len(p)


def fit_weights(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Weights on the simplex that maximise AUC of ``P @ w`` (columns are models)."""
    k = P.shape[1]

    def loss(z):
        w = np.exp(z) / np.exp(z).sum()  # softmax keeps weights positive and summing to 1
        return -roc_auc_score(y, P @ w)

    best = minimize(loss, np.zeros(k), method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-7})
    z = best.x
    return np.exp(z) / np.exp(z).sum()


def honest_auc(P: np.ndarray, y: np.ndarray) -> float:
    """AUC of the blend when weights are fitted on other folds than the one scored."""
    pred = np.zeros(len(y))
    for tr, va in folds(y):
        w = fit_weights(P[tr], y[tr])
        pred[va] = P[va] @ w
    return roc_auc_score(y, pred)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="+", help="experiments to blend")
    parser.add_argument("--name", required=True, help="name to save the blend under in oof/")
    parser.add_argument("--equal", action="store_true", help="save the equal-weight blend instead of tuned weights")
    args = parser.parse_args()

    _, y, *_ = load()
    y = y.to_numpy()
    oofs, tests = zip(*(load_oof(n) for n in args.names), strict=True)
    P = np.column_stack([to_rank(o) for o in oofs])
    T = np.column_stack([to_rank(t) for t in tests])

    for n, col in zip(args.names, P.T, strict=True):
        print(f"  {n:<24} OOF AUC {roc_auc_score(y, col):.5f}")
    print(f"  {'equal weights':<24} OOF AUC {roc_auc_score(y, P.mean(axis=1)):.5f}")

    w = fit_weights(P, y)
    print("  weights:", {n: round(float(x), 3) for n, x in zip(args.names, w, strict=True)})
    print(f"  {'tuned weights':<24} OOF AUC {roc_auc_score(y, P @ w):.5f} (optimistic)")
    print(f"  {'tuned, cross-validated':<24} OOF AUC {honest_auc(P, y):.5f}")

    if args.equal:
        w = np.full(len(args.names), 1 / len(args.names))
    np.savez_compressed(OOF_DIR / f"{args.name}.npz", oof=P @ w, test=T @ w)
    print(f"Saved oof/{args.name}.npz ({'equal' if args.equal else 'tuned'} weights)")


if __name__ == "__main__":
    main()
