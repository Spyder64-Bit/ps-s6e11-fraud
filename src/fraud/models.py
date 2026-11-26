"""Model wrappers with the ``fit_predict`` signature used by :func:`fraud.cv.run_cv`.

Each model early-stops on the validation fold. With ~140k validation rows
per fold the optimism this adds is tiny, and every model gets the same
treatment, so comparisons stay fair.
"""

from __future__ import annotations

import catboost as cb
import lightgbm as lgb
import numpy as np
import xgboost as xgb

from fraud.data import CATEGORICAL

SEED = 42


def lightgbm(**params):
    base = dict(
        objective="binary",
        learning_rate=0.03,
        n_estimators=5000,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=1.0,
        random_state=SEED,
        verbose=-1,
        n_jobs=-1,
    )
    base.update(params)

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        model = lgb.LGBMClassifier(**base)
        model.fit(
            X_tr,
            y_tr,
            eval_X=(X_va,),
            eval_y=(y_va,),
            eval_metric="auc",
            callbacks=[lgb.early_stopping(200, verbose=False)],
        )
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]

    return fit_predict, base


def xgboost(**params):
    base = dict(
        objective="binary:logistic",
        eval_metric="auc",
        learning_rate=0.03,
        n_estimators=5000,
        max_depth=6,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=1.0,
        tree_method="hist",
        enable_categorical=True,
        max_cat_to_onehot=1,
        early_stopping_rounds=200,
        random_state=SEED,
        n_jobs=-1,
    )
    base.update(params)

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        model = xgb.XGBClassifier(**base)
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]

    return fit_predict, base


def catboost(**params):
    base = dict(
        loss_function="Logloss",
        eval_metric="AUC",
        learning_rate=0.06,
        iterations=5000,
        depth=6,
        l2_leaf_reg=3.0,
        random_seed=SEED,
        od_type="Iter",
        od_wait=200,
        verbose=False,
        thread_count=-1,
    )
    base.update(params)

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        cats = [c for c in CATEGORICAL if c in X_tr.columns]

        def prep(X):
            X = X.copy()
            for c in cats:
                X[c] = X[c].astype(str)
            return X

        model = cb.CatBoostClassifier(**base, cat_features=cats)
        model.fit(prep(X_tr), y_tr, eval_set=(prep(X_va), y_va), use_best_model=True)
        return model.predict_proba(prep(X_va))[:, 1], model.predict_proba(prep(X_te))[:, 1]

    return fit_predict, base


def rank(a: np.ndarray) -> np.ndarray:
    """Rank-normalise predictions to [0, 1]; AUC only depends on order."""
    return (np.argsort(np.argsort(a)) + 0.5) / len(a)
