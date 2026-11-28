import numpy as np
import pandas as pd

from fraud.data import BOOLEAN
from fraud.zones import demote, fit_edges, in_zone


def _frame(mrs, vel=None):
    n = len(mrs)
    X = pd.DataFrame({"merchant_risk_score": mrs, "velocity_score": vel if vel is not None else [50.0] * n})
    X["cvv_retry_count"] = 0
    X["prior_disputes"] = 0
    for c in BOOLEAN:
        X[c] = 0
    return X


def test_edge_is_the_lowest_fraud_and_the_zone_is_strictly_below_it():
    X = _frame([5.0, 10.0, 13.1, 20.0, 13.1])
    y = np.array([0, 0, 1, 0, 0])
    edges = fit_edges(X, y, ["low_merchant_risk"])
    assert edges["low_merchant_risk"] == 13.1
    assert in_zone(X, edges).tolist() == [True, True, False, False, False]


def test_demote_puts_zone_rows_below_everything_and_keeps_their_order():
    pred = np.array([0.9, 0.01, 0.5, 0.3])
    zone = np.array([True, False, False, True])
    out = demote(pred, zone)
    assert out[zone].max() < out[~zone].min()
    assert out[0] > out[3]  # order inside the zone is kept
