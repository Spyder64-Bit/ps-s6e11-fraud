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
    "cat_base": (models.catboost, {}, False, []),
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
        "pair_te": lambda: features.te(features.pairs().columns),
        "drop_pairs": lambda: features.drop(features.pairs().columns),
    }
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
