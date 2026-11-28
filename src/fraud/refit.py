"""Refit an experiment on all training rows for its test predictions.

``fraud.run`` predicts the test set with the average of the five fold models,
each trained on 80% of the rows. This module trains one model on all 700,000
rows instead:

1. Fold 0 is trained as in CV, with early stopping, to find the number of
   trees (tree models only). Its AUC must match the logged OOF on that fold,
   which checks that the model is the one CV scored.
2. The model is trained on every row with that many trees times ``SCALE``
   (more rows support more trees) and no validation set.

The result is saved as ``oof/<name>_full.npz``: the experiment's original OOF
predictions, so blends are still weighted and scored on CV, plus the new test
predictions. CV cannot score a full-data model, so ``reports/refits.csv``
logs the checks that can be made: the fold-0 AUC and how closely the new
test predictions agree with the fold average.

Usage::

    python -m fraud.refit glm_k glmb_k4
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from fraud import features, models
from fraud.cv import OOF_DIR, folds, load_oof
from fraud.data import ROOT, load
from fraud.run import EXPERIMENTS, build_steps

SCALE = 1.2
LOG = ROOT / "reports" / "refits.csv"


def rounds_key(factory, kwargs: dict) -> str | None:
    """Name of the tree-count parameter, or None for models without one."""
    if factory in (models.lightgbm, models.xgboost):
        return "n_estimators"
    if factory is models.catboost:
        return "iterations"
    if factory is models.glm_boost:
        return "iterations" if kwargs.get("tree") == "cat" else "n_estimators"
    if factory in (models.key_glm, models.logistic):
        return None
    if factory is models.realmlp and kwargs.get("use_early_stopping") is False and "stop_epoch" in kwargs:
        return None  # trains a fixed number of epochs; the validation frame is only logged
    raise ValueError(f"{factory.__name__} cannot be refitted: it picks its epoch on the validation fold")


def refit(name: str, X, y, X_test, X_orig, y_orig) -> dict:
    factory, kwargs, use_orig, step_names = EXPERIMENTS[name]
    if use_orig:
        raise ValueError(f"{name} trains on the original rows too; not supported")
    key = rounds_key(factory, kwargs)
    oof, test_cv = load_oof(name)
    steps = lambda: build_steps(step_names, X, X_test, X_orig, y_orig)  # noqa: E731 - fresh steps per fit
    # Labelled training rows stand in for the validation frame, which a full fit does
    # not have. Nothing is chosen on them: tree counts are fixed, networks only log them.
    dummy_X, dummy_y = X.head(1000), y.head(1000)
    start = time.perf_counter()
    row = {"name": name, "fold0_auc": None, "fold0_logged": None, "best_trees": None, "full_trees": None}

    extra = {}
    if key is not None:
        fit_predict, _ = factory(**kwargs)
        tr, va = folds(y)[0]
        va_pred, _ = features.with_steps(fit_predict, steps())(X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va], dummy_X)
        row["fold0_auc"] = roc_auc_score(y.iloc[va], va_pred)
        row["fold0_logged"] = roc_auc_score(y.iloc[va], oof[va])
        row["best_trees"] = fit_predict.best_rounds[0]
        row["full_trees"] = round(row["best_trees"] * SCALE)
        auc, logged = row["fold0_auc"], row["fold0_logged"]
        print(f"  [{name}] fold 0: AUC {auc:.5f} (logged {logged:.5f}), {row['best_trees']} trees")
        extra = {"fixed": True, key: row["full_trees"]}

    fit_predict, _ = factory(**kwargs, **extra)
    _, test_full = features.with_steps(fit_predict, steps())(X, y, dummy_X, dummy_y, X_test)

    row["spearman_vs_fold_avg"] = spearmanr(test_full, test_cv).statistic
    row["seconds"] = round(time.perf_counter() - start, 1)
    row["timestamp"] = datetime.now().isoformat(timespec="seconds")
    print(f"  [{name}] full fit: Spearman vs fold average {row['spearman_vs_fold_avg']:.5f} ({row['seconds']}s)")

    np.savez_compressed(OOF_DIR / f"{name}_full.npz", oof=oof, test=test_full)
    pd.DataFrame([row]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="+", help="experiments to refit")
    args = parser.parse_args()
    unknown = set(args.names) - set(EXPERIMENTS)
    if unknown:
        parser.error(f"unknown experiments: {sorted(unknown)}")
    X, y, X_test, X_orig, y_orig = load()
    for name in args.names:
        refit(name, X, y, X_test, X_orig, y_orig)


if __name__ == "__main__":
    main()
