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


def realmlp(**params):
    """RealMLP (Holzmüller et al., 2024) via pytabkit, on the GPU if available.

    A neural network with robust scaling and periodic numeric embeddings. It
    makes different mistakes from tree ensembles, which is what a blend needs.
    The epoch with the best validation AUC is kept (pytabkit's ``X_val``).
    """
    import torch
    from pytabkit import RealMLP_TD_Classifier

    base = dict(
        device="cuda" if torch.cuda.is_available() else "cpu",
        random_state=SEED,
        n_epochs=16,
        batch_size=1024,
        lr=0.04,
        use_ls=False,  # label smoothing hurts ranking metrics such as AUC
        val_metric_name="1-auc_ovr",
        verbosity=0,
    )
    base.update(params)

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        model = RealMLP_TD_Classifier(**base)
        model.fit(X_tr, y_tr.to_numpy(), X_val=X_va, y_val=y_va.to_numpy())
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]

    return fit_predict, base


def logistic(**params):
    """Logistic regression with spline-expanded numeric features.

    The original dataset's labels look close to a logistic formula (logistic
    regression beats LightGBM there), so a smooth linear model adds a view of
    the data that tree ensembles approximate only in steps.
    """
    from sklearn.compose import ColumnTransformer, make_column_selector
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

    base = dict(C=0.5, n_knots=6, max_iter=3000)
    base.update(params)

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        prep = ColumnTransformer(
            [
                (
                    "num",
                    make_pipeline(StandardScaler(), SplineTransformer(n_knots=base["n_knots"], degree=3)),
                    make_column_selector(dtype_include="number"),
                ),
                ("cat", OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_include="category")),
            ]
        )
        model = make_pipeline(prep, LogisticRegression(C=base["C"], max_iter=base["max_iter"]))
        model.fit(X_tr, y_tr)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]

    return fit_predict, base


def tabm(**params):
    """TabM (Gorishniy et al., 2025) via pytabkit: an efficient ensemble of MLPs
    that share most weights. A second, differently built neural network for the blend."""
    import torch
    from pytabkit import TabM_D_Classifier

    base = dict(
        device="cuda" if torch.cuda.is_available() else "cpu",
        random_state=SEED,
        batch_size=1024,
        n_epochs=20,
        patience=4,
        val_metric_name="1-auc_ovr",
        verbosity=0,
    )
    base.update(params)

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        model = TabM_D_Classifier(**base)
        model.fit(X_tr, y_tr.to_numpy(), X_val=X_va, y_val=y_va.to_numpy())
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]

    return fit_predict, base
