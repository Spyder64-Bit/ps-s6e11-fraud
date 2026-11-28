"""Model wrappers with the ``fit_predict`` signature used by :func:`fraud.cv.run_cv`.

Each model early-stops on the validation fold. With ~140k validation rows
per fold the optimism this adds is tiny, and every model gets the same
treatment, so comparisons stay fair.

Tree models record the number of trees early stopping kept in
``fit_predict.best_rounds``. With ``fixed=True`` they train exactly
``n_estimators`` (CatBoost: ``iterations``) trees without a validation set,
which is how :mod:`fraud.refit` trains on all rows.
"""

from __future__ import annotations

import catboost as cb
import lightgbm as lgb
import numpy as np
import xgboost as xgb

from fraud.data import CATEGORICAL

SEED = 42


def lightgbm(fixed: bool = False, **params):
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
        if fixed:
            model.fit(X_tr, y_tr)
        else:
            model.fit(
                X_tr,
                y_tr,
                eval_X=(X_va,),
                eval_y=(y_va,),
                eval_metric="auc",
                callbacks=[lgb.early_stopping(200, verbose=False)],
            )
            fit_predict.best_rounds.append(model.best_iteration_)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]

    fit_predict.best_rounds = []
    return fit_predict, base


def xgboost(fixed: bool = False, **params):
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
        if fixed:
            model = xgb.XGBClassifier(**_no_early_stop(base))
            model.fit(X_tr, y_tr, verbose=False)
        else:
            model = xgb.XGBClassifier(**base)
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            fit_predict.best_rounds.append(model.best_iteration + 1)
        return model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]

    fit_predict.best_rounds = []
    return fit_predict, base


def _no_early_stop(params: dict) -> dict:
    return {k: v for k, v in params.items() if k != "early_stopping_rounds"}


def catboost(fixed: bool = False, **params):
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
        if fixed:
            model.fit(prep(X_tr), y_tr)
        else:
            model.fit(prep(X_tr), y_tr, eval_set=(prep(X_va), y_va), use_best_model=True)
            fit_predict.best_rounds.append(model.get_best_iteration() + 1)
        return model.predict_proba(prep(X_va))[:, 1], model.predict_proba(prep(X_te))[:, 1]

    fit_predict.best_rounds = []
    return fit_predict, base


def rank(a: np.ndarray) -> np.ndarray:
    """Rank-normalise predictions to [0, 1]; AUC only depends on order."""
    return (np.argsort(np.argsort(a)) + 0.5) / len(a)


def _free_gpu(model) -> None:
    """Release a network's GPU memory before the next fold (4 GB cards run out otherwise)."""
    import gc

    import torch

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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
        out = model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]
        _free_gpu(model)
        return out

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


def _fit_key_glm(X_tr, y_tr, base):
    """Fit the key GLM; return a function giving its margin (log-odds) for any frame."""
    import pandas as pd
    from scipy import sparse
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    te_cols = [c for c in X_tr.columns if c.endswith("__te")]
    key_cols = [c for c in X_tr.columns if c not in te_cols]
    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=base["min_frequency"])
    scaler = StandardScaler()

    def logit(X):
        p = np.clip(X[te_cols].to_numpy(dtype=float), 1e-5, 1 - 1e-5)
        return np.log(p) - np.log1p(-p)

    def keys(X):
        return pd.DataFrame({c: X[c].astype(str) for c in key_cols}, index=X.index)

    A_tr = sparse.hstack([onehot.fit_transform(keys(X_tr)), scaler.fit_transform(logit(X_tr))], format="csr")
    model = LogisticRegression(C=base["C"], max_iter=base["max_iter"], tol=base["tol"])
    model.fit(A_tr, y_tr)

    def margin(X):
        A = sparse.hstack([onehot.transform(keys(X)), scaler.transform(logit(X))], format="csr")
        return model.decision_function(A)

    return margin


GLM = dict(C=0.01, min_frequency=5, max_iter=1000, tol=1e-6)


def key_glm(**params):
    """Logistic regression on "keys": every raw value and digit key enters twice,
    as a one-hot category (values seen fewer than ``min_frequency`` times pooled)
    and as the standardised logit of its target encoding (the ``__te`` columns,
    made by a feature step inside the fold). Strong L2 (small C) keeps the
    thousands of one-hot weights close to zero unless the data insists.
    """
    base = {**GLM, **params}

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        margin = _fit_key_glm(X_tr, y_tr, base)
        return _sigmoid(margin(X_va)), _sigmoid(margin(X_te))

    return fit_predict, base


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def glm_boost(
    tree: str = "lgb", tree_drop: list[str] | None = None, glm: dict | None = None, fixed: bool = False, **params
):
    """A shallow tree ensemble (``tree``: lgb, xgb or cat) that starts from the key
    GLM's margin instead of from zero, so the trees only model what the additive
    GLM leaves over.

    The GLM is fitted on the training fold and its margin there is in-sample.
    With strong L2 the optimism is small, and the validation fold, which neither
    model saw, measures whatever is left of it. ``tree_drop`` lists GLM-only
    columns the trees do not get.
    """
    glm_base = {**GLM, **(glm or {})}
    _, base = {"lgb": lightgbm, "xgb": xgboost, "cat": catboost}[tree](**params)
    base = {**base, "tree": tree, "glm": glm_base}
    p = {k: v for k, v in base.items() if k not in ("tree", "glm")}

    def fit_lgb(X_tr, y_tr, m_tr, X_va, y_va, m_va):
        model = lgb.LGBMClassifier(**p)
        if fixed:
            model.fit(X_tr, y_tr, init_score=m_tr)
        else:
            model.fit(
                X_tr,
                y_tr,
                init_score=m_tr,
                eval_X=(X_va,),
                eval_y=(y_va,),
                eval_init_score=[m_va],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(200, verbose=False)],
            )
            fit_predict.best_rounds.append(model.best_iteration_)
        return lambda X, m: model.predict(X, raw_score=True) + m

    def fit_xgb(X_tr, y_tr, m_tr, X_va, y_va, m_va):
        if fixed:
            model = xgb.XGBClassifier(**_no_early_stop(p))
            model.fit(X_tr, y_tr, base_margin=m_tr, verbose=False)
        else:
            model = xgb.XGBClassifier(**p)
            model.fit(X_tr, y_tr, base_margin=m_tr, eval_set=[(X_va, y_va)], base_margin_eval_set=[m_va], verbose=False)
            fit_predict.best_rounds.append(model.best_iteration + 1)
        return lambda X, m: model.predict(X, output_margin=True, base_margin=m)

    def fit_cat(X_tr, y_tr, m_tr, X_va, y_va, m_va):
        cats = [c for c in CATEGORICAL if c in X_tr.columns]
        prep = lambda X: X.assign(**{c: X[c].astype(str) for c in cats})  # noqa: E731
        model = cb.CatBoostClassifier(**p, cat_features=cats)
        train = cb.Pool(prep(X_tr), y_tr, cat_features=cats, baseline=m_tr)
        if fixed:
            model.fit(train)
        else:
            model.fit(train, eval_set=cb.Pool(prep(X_va), y_va, cat_features=cats, baseline=m_va), use_best_model=True)
            fit_predict.best_rounds.append(model.get_best_iteration() + 1)
        # Predicting on a pool without baseline gives the trees' part only; add the GLM's.
        return lambda X, m: model.predict(cb.Pool(prep(X), cat_features=cats), prediction_type="RawFormulaVal") + m

    fit = {"lgb": fit_lgb, "xgb": fit_xgb, "cat": fit_cat}[tree]

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        margin = _fit_key_glm(X_tr, y_tr, glm_base)
        m_tr, m_va, m_te = margin(X_tr), margin(X_va), margin(X_te)
        cut = lambda X: X.drop(columns=[c for c in (tree_drop or []) if c in X.columns])  # noqa: E731
        raw = fit(cut(X_tr), y_tr, m_tr, cut(X_va), y_va, m_va)
        return _sigmoid(raw(cut(X_va), m_va)), _sigmoid(raw(cut(X_te), m_te))

    fit_predict.best_rounds = []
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
        out = model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]
        _free_gpu(model)
        return out

    return fit_predict, base
