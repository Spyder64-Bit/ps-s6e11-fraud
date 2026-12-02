"""Run named experiments through the shared CV harness.

Usage::

    python -m fraud.run lgb_base lgb_orig
    python -m fraud.run --list
"""

from __future__ import annotations

import argparse

from fraud import features, models
from fraud.cv import run_cv
from fraud.data import load

FAST = {"learning_rate": 0.08}  # quicker runs for comparing feature ideas
F = ["digits", "all_te"]  # the feature set that won the comparisons (see reports/experiments.csv)
F2 = F + ["digit_freq"]  # + value counts: better in 4 of 5 folds (lgb_fast_freq2)

K_GLM = ["keys", "key_te"]
K_TREE = K_GLM + ["drop_keys"]  # keep raw values, their encodings, cents and encoded keys
RAW_KEYS = [k for k in features.KEYS if not k.endswith("__cent")]  # GLM-only inputs
# yekenot's RealMLP settings: 8 networks trained side by side for exactly 2 epochs, so
# the validation fold never picks an epoch.
YK_MLP = dict(
    n_ens=8, n_epochs=2, stop_epoch=2, batch_size=288, use_early_stopping=False,
    lr=0.053, wd=0.018, sq_mom=0.988, lr_sched="flat_anneal", wd_sched="cos_log_15",
    first_layer_lr_factor=0.25, embedding_size=5, max_one_hot_cat_size=16,
    hidden_sizes=[512, 256, 128], act="silu", p_drop=0.05, p_drop_sched="pow5",
    plr_hidden_1=16, plr_hidden_2=8, plr_act_name="gelu", plr_lr_factor=0.1151, plr_sigma=0.75,
    use_ls=True, ls_eps=0.01, ls_eps_sched="sqrt_cos", add_front_scale=False,
    bias_init_mode="neg-uniform-dynamic-2",
    tfms=["one_hot", "median_center", "robust_scale", "smooth_clip", "embedding", "l2_normalize"],
)  # fmt: skip
VC = ["value_cats", "value_cat_te"]
SHALLOW = {"num_leaves": 4, "min_child_samples": 100, "colsample_bytree": 0.5, "learning_rate": 0.03}

# name -> (model factory, factory kwargs, use original rows?, feature steps)
EXPERIMENTS = {
    "lgb_base": (models.lightgbm, {}, False, []),
    "lgb_orig": (models.lightgbm, {}, True, []),
    "lgb_fast": (models.lightgbm, FAST, False, []),
    "lgb_fast_origte": (models.lightgbm, FAST, False, ["orig_te"]),
    "lgb_fast_freq": (models.lightgbm, FAST, False, ["freq"]),
    "lgb_fast_te": (models.lightgbm, FAST, False, ["te"]),
    "lgb_fast_all": (models.lightgbm, FAST, False, ["orig_te", "freq", "te"]),
    "lgb_fast_digits": (models.lightgbm, FAST, False, ["digits"]),
    "lgb_fast_digits_te": (models.lightgbm, FAST, False, ["digits", "digit_te"]),
    "lgb_fast_digits_teall": (models.lightgbm, FAST, False, ["digits", "all_te"]),
    "lgb_fast_digits_te_orig": (models.lightgbm, FAST, False, ["digits", "digit_te", "orig_te"]),
    "lgb_fast_teall_pairs": (models.lightgbm, FAST, False, ["digits", "all_te", "pairs", "pair_te", "drop_pairs"]),
    "xgb_fast_digits_te": (models.xgboost, {"learning_rate": 0.08}, False, ["digits", "digit_te"]),
    # Final models: chosen feature set, slower learning rates.
    "lgb_f": (models.lightgbm, {"learning_rate": 0.02}, False, F),
    "xgb_f": (models.xgboost, {"learning_rate": 0.02}, False, F),
    "cat_f": (models.catboost, {"learning_rate": 0.05}, False, F),
    "lgb_fast_freq2": (models.lightgbm, FAST, False, F + ["digit_freq"]),
    "lgb_fast_fine": (models.lightgbm, FAST, False, ["digits_fine", "fine_te"]),
    "lgb_fast_fine_freq2": (models.lightgbm, FAST, False, ["digits_fine", "fine_te", "digit_freq"]),
    "mlp_f_e32_s1": (models.realmlp, {"n_epochs": 32, "random_state": 1}, False, F),
    "mlp_f_e32_s2": (models.realmlp, {"n_epochs": 32, "random_state": 2}, False, F),
    "lr_f": (models.logistic, {}, False, F),
    "lgb_f2": (models.lightgbm, {"learning_rate": 0.02}, False, F2),
    "xgb_f2": (models.xgboost, {"learning_rate": 0.02}, False, F2),
    "cat_f2": (models.catboost, {"learning_rate": 0.05}, False, F2),
    "lr_f2": (models.logistic, {}, False, F2),
    "tabm_f2": (models.tabm, {}, False, F2),
    "mlp_f2_s0": (models.realmlp, {"n_epochs": 32}, False, F2),
    "mlp_f2_s1": (models.realmlp, {"n_epochs": 32, "random_state": 1}, False, F2),
    "mlp_f2_s2": (models.realmlp, {"n_epochs": 32, "random_state": 2}, False, F2),
    "mlp_f": (models.realmlp, {}, False, F),
    "mlp_raw": (models.realmlp, {}, False, []),
    "mlp_f_e32": (models.realmlp, {"n_epochs": 32}, False, F),
    "xgb_base": (models.xgboost, {}, False, []),
    # 27 Nov. Tried on folds 0-1 and dropped: group mean/deviation "profile" features
    # for LightGBM (-0.0001/-0.0003), a one-hot-only logistic regression (0.944 on fold 0)
    # and one-hot pairs of low-cardinality columns in the spline LR (-0.005 on fold 0).
    # K: digit keys (cent, integer, tens, tenths, leading digits, length), target-encoded
    # with the raw values. Shallow trees: the target is close to additive.
    "glm_k": (models.key_glm, {}, False, K_GLM),
    "lgb_k4": (models.lightgbm, SHALLOW, False, K_TREE),
    "lgb_k31": (models.lightgbm, {"learning_rate": 0.03}, False, K_TREE),  # ablation: default 31 leaves
    "glmb_k4": (
        models.glm_boost,
        {**SHALLOW, "tree_drop": [k for k in features.KEYS if not k.endswith("__cent")]},
        False,
        K_GLM,
    ),
    "glmb_k4_slow": (
        models.glm_boost,
        {**SHALLOW, "learning_rate": 0.015, "tree_drop": [k for k in features.KEYS if not k.endswith("__cent")]},
        False,
        K_GLM,
    ),
    "glmb_xgb2": (
        models.glm_boost,
        {"tree": "xgb", "max_depth": 2, "colsample_bytree": 0.5, "min_child_weight": 20, "tree_drop": RAW_KEYS},
        False,
        K_GLM,
    ),
    "glmb_cat3": (
        models.glm_boost,
        {"tree": "cat", "depth": 3, "learning_rate": 0.06, "tree_drop": RAW_KEYS},
        False,
        K_GLM,
    ),
    # 28 Nov: seed bags of the best single models (the GLM is deterministic; the seed
    # changes the trees' row and column sampling).
    **{
        f"glmb_k4_s{s}": (models.glm_boost, {**SHALLOW, "random_state": s, "tree_drop": RAW_KEYS}, False, K_GLM)
        for s in (1, 2, 3)
    },
    **{
        f"glmb_cat3_s{s}": (
            models.glm_boost,
            {"tree": "cat", "depth": 3, "learning_rate": 0.06, "random_seed": s, "tree_drop": RAW_KEYS},
            False,
            K_GLM,
        )
        for s in (1, 2)
    },
    "xgb_k2": (models.xgboost, {"max_depth": 2, "colsample_bytree": 0.5, "min_child_weight": 20}, False, K_TREE),
    "cat_k3": (models.catboost, {"depth": 3, "learning_rate": 0.06}, False, K_TREE),
    "mlp_k": (models.realmlp, {"n_epochs": 32}, False, K_TREE),
    "tabm_k": (models.tabm, {}, False, K_TREE),
    "tabm_k_s1": (models.tabm, {"random_state": 1}, False, K_TREE),
    "cat_base": (models.catboost, {}, False, []),
    # 28 Nov: a network that sees each value as a category (an embedding per value).
    "mlp_vc": (models.realmlp, YK_MLP, False, VC),
    **{f"mlp_vc_s{s}": (models.realmlp, {**YK_MLP, "random_state": s}, False, VC) for s in (1, 2, 3)},
    "mlp_vc_k": (models.realmlp, YK_MLP, False, ["value_cats_k", "value_cat_te"]),  # + digit keys as categories
    "mlp_vc_e3": (models.realmlp, {**YK_MLP, "n_epochs": 3, "stop_epoch": 3}, False, VC),
    # + the original rows (not run before the deadline)
    "mlp_vc_o": (models.realmlp, YK_MLP, True, ["value_cats_o", "value_cat_te"]),
    "mlp_vc_note": (models.realmlp, YK_MLP, False, ["value_cats"]),  # values as categories only, no encodings
    # The value-category network's crosses, one-hot in the GLM and encoded for the trees.
    "glm_kx": (models.key_glm, {}, False, K_GLM + ["crosses", "cross_te"]),
    "glmb_k4_x": (
        models.glm_boost,
        {**SHALLOW, "tree_drop": RAW_KEYS + features.VALUE_CAT_TE[:2]},
        False,
        K_GLM + ["crosses", "cross_te"],
    ),
    # Encoder bags: the encoder's seed decides how training rows are cross-fitted, so
    # it changes the GLM as well as the trees.
    **{
        f"glmb_k4_e{s}": (models.glm_boost, {**SHALLOW, "tree_drop": RAW_KEYS}, False, ["keys", f"key_te_s{s}"])
        for s in (1, 2, 3)
    },
}


def build_steps(names, X, X_test, X_orig, y_orig):
    factories = {
        "orig_te": lambda: features.orig_te(X_orig, y_orig),
        "freq": lambda: features.freq([X, X_test, X_orig]),
        "te": lambda: features.te(),
        "digits": lambda: features.digits(),
        "digit_te": lambda: features.te(features.DIGIT_TE),
        "all_te": lambda: features.te(features.ALL_TE),
        "digits_fine": lambda: features.digits(fine=True),
        "fine_te": lambda: features.te(features.FINE_TE),
        "digit_freq": lambda: features.digit_freq([X, X_test, X_orig]),
        "pairs": lambda: features.pairs(),
        "keys": lambda: features.keys(),
        "key_te": lambda: features.te(list(X.columns) + features.KEYS, smooth=20.0),
        "drop_keys": lambda: features.drop([k for k in features.KEYS if not k.endswith("__cent")]),
        "pair_te": lambda: features.te(features.pairs().columns),
        "value_cats": lambda: features.value_cats([X, X_test]),
        "value_cats_o": lambda: features.value_cats([X, X_test, X_orig]),
        "value_cats_k": lambda: features.value_cats([X, X_test], digit_keys=True),
        "value_cat_te": lambda: features.te(features.VALUE_CAT_TE),
        "drop_pairs": lambda: features.drop(features.pairs().columns),
        "crosses": lambda: features.crosses(),
        "cross_te": lambda: features.te(features.VALUE_CAT_TE[:2], smooth=20.0),
    }
    for s in range(1, 10):
        factories[f"key_te_s{s}"] = lambda s=s: features.te(list(X.columns) + features.KEYS, seed=s, smooth=20.0)
    return [factories[n]() for n in names]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="experiments to run")
    parser.add_argument("--list", action="store_true", help="list experiments and exit")
    args = parser.parse_args()

    if args.list or not args.names:
        print("\n".join(EXPERIMENTS))
        return
    unknown = set(args.names) - set(EXPERIMENTS)
    if unknown:
        parser.error(f"unknown experiments: {sorted(unknown)}")

    X, y, X_test, X_orig, y_orig = load()
    for name in args.names:
        factory, kwargs, use_orig, step_names = EXPERIMENTS[name]
        fit_predict, params = factory(**kwargs)
        if step_names:
            fit_predict = features.with_steps(fit_predict, build_steps(step_names, X, X_test, X_orig, y_orig))
        params = {**params, "features": step_names}
        run_cv(name, fit_predict, X, y, X_test, extra=(X_orig, y_orig) if use_orig else None, params=params)


if __name__ == "__main__":
    main()
