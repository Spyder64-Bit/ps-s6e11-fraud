"""Cross-validation harness shared by every experiment.

* One fixed set of stratified folds, so every model is scored on the same
  splits and their out-of-fold (OOF) predictions can be blended fairly.
* Optional extra training data (the original dataset) is added to the
  *training* side of each fold only. Validation is always competition data,
  which is what the leaderboard scores.
* Each run saves its OOF and averaged test predictions to ``oof/<name>.npz``
  and appends a row to ``reports/experiments.csv``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from fraud.data import ROOT

N_FOLDS = 5
SEED = 42
OOF_DIR = ROOT / "oof"
LOG = ROOT / "reports" / "experiments.csv"

# fit_predict(X_train, y_train, X_valid, y_valid, X_test) -> (valid_pred, test_pred)
FitPredict = Callable[[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame], tuple[np.ndarray, np.ndarray]]


def folds(y: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    return list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))


def run_cv(
    name: str,
    fit_predict: FitPredict,
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    extra: tuple[pd.DataFrame, pd.Series] | None = None,
    params: dict | None = None,
    save: bool = True,
) -> dict:
    oof = np.zeros(len(y))
    test_pred = np.zeros(len(X_test))
    fold_auc = []
    start = time.perf_counter()

    for k, (tr, va) in enumerate(folds(y)):
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        if extra is not None:
            X_tr = pd.concat([X_tr, extra[0]], ignore_index=True)
            y_tr = pd.concat([y_tr, extra[1]], ignore_index=True)
        va_pred, te_pred = fit_predict(X_tr, y_tr, X.iloc[va], y.iloc[va], X_test)
        oof[va] = va_pred
        test_pred += te_pred / N_FOLDS
        fold_auc.append(roc_auc_score(y.iloc[va], va_pred))
        print(f"  [{name}] fold {k}: AUC {fold_auc[-1]:.5f}", flush=True)

    result = {
        "name": name,
        "cv_auc": roc_auc_score(y, oof),
        "fold_std": float(np.std(fold_auc)),
        "extra_data": extra is not None,
        "seconds": round(time.perf_counter() - start, 1),
        "params": json.dumps(params or {}, sort_keys=True, default=str),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    print(f"  [{name}] OOF AUC {result['cv_auc']:.5f} (fold std {result['fold_std']:.5f}, {result['seconds']}s)")

    if save:
        OOF_DIR.mkdir(exist_ok=True)
        np.savez_compressed(OOF_DIR / f"{name}.npz", oof=oof, test=test_pred)
        LOG.parent.mkdir(exist_ok=True)
        pd.DataFrame([result]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    return result


def load_oof(name: str) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(OOF_DIR / f"{name}.npz")
    return d["oof"], d["test"]
