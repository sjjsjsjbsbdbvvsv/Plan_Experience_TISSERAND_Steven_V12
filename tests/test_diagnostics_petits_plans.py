"""Un plan sans aucun défaut ne doit alerter que dans 5 % des cas."""

from itertools import product

import numpy as np
import pandas as pd

from doe import compute_diagnostics, fit_doe_model


def test_false_alert_rates_stay_near_five_percent():
    rng = np.random.default_rng(4)
    design = pd.DataFrame(list(product([-1, 1], repeat=3)) * 2, columns=list("ABC"))
    alerts = np.zeros(2)
    for _ in range(200):
        design["y"] = 10 + rng.normal(size=len(design))
        tests = compute_diagnostics(fit_doe_model(design, response="y", factors=list("ABC"))).tests
        p = tests.set_index("Test")["p"]
        alerts += [p.filter(like=name).iloc[0] <= 0.05 for name in ("Breusch", "Durbin")]
    assert (alerts / 200 < 0.10).all()


def test_a_drift_and_a_funnel_are_still_seen():
    rng = np.random.default_rng(5)
    design = pd.DataFrame({"A": np.tile([-1.0, 1.0], 20)})
    drift = design.assign(y=5 * design["A"] + np.linspace(0, 6, 40) + rng.normal(0, 0.3, 40))
    funnel = design.assign(y=10 * design["A"] + rng.normal(size=40) * np.where(design["A"] > 0, 5, 0.3))
    for data, name in ((drift, "Durbin"), (funnel, "Breusch")):
        tests = compute_diagnostics(fit_doe_model(data, response="y", factors=["A"])).tests
        assert tests.set_index("Test")["p"].filter(like=name).iloc[0] <= 0.05
