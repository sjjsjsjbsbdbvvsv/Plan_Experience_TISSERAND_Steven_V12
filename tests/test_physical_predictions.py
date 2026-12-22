"""La prévision doit retrouver une réponse connue, exprimée en unités atelier."""

import numpy as np
import pandas as pd
import pytest

from doe.designs import (
    FactorSpec,
    central_composite_design,
    code_physical,
    full_factorial,
    hadamard_screening,
    taguchi_design,
)
from doe.modeling import AnalysisConfig, fit_doe_model
from doe.optimization import ResponseGoal, optimize_responses

A = FactorSpec("A", low=30, high=50, center=40)
B = FactorSpec("B", low=300, high=500, center=400)
C = FactorSpec("C", low=0, high=1)
MATERIAL = FactorSpec("M", kind="categorical", low="PP", high="ABS", levels=["PP", "ABS"])


def truth(row):
    return row["A"] + row["B"] / 10 + (5 if row.get("M") == "ABS" else 0)


def fit(result, factors, block=None):
    frame = code_physical(result.design, factors)
    frame["Y"] = [truth(row) for _, row in result.design.iterrows()]
    if block:
        frame["Y"] += np.where(frame[block] == 1, -3.0, 3.0)
    return fit_doe_model(
        frame,
        response="Y",
        factors=[factor.name for factor in factors],
        categorical_factors=[factor.name for factor in factors if factor.kind == "categorical"],
        config=AnalysisConfig(include_interactions=False, block_column=block),
        model_units="coded",
        factor_metadata={
            factor.name: {
                "kind": factor.kind,
                "low": factor.low,
                "high": factor.high,
                "center": factor.midpoint(),
                "levels": factor.physical_levels(),
            }
            for factor in factors
        },
    )


@pytest.mark.parametrize(
    ("result", "factors", "point"),
    [
        (taguchi_design([A, B], "L4"), [A, B], {}),
        (taguchi_design([A, B], "L9"), [A, B], {}),
        (central_composite_design([A, B], alpha_mode="rotatable"), [A, B], {}),
        (full_factorial([A, B, MATERIAL]), [A, B, MATERIAL], {"M": "ABS"}),
    ],
)
def test_prediction_recovers_known_response(result, factors, point):
    setting = {"A": 50, "B": 500, **point}
    predicted = fit(result, factors).predict_physical(pd.DataFrame([setting]))["mean"].iloc[0]
    assert predicted == pytest.approx(truth(setting))


def test_unequal_levels_are_coded_from_their_real_value():
    uneven = FactorSpec("A", low=30, high=50, levels=[30, 35, 50])
    model = fit(full_factorial([uneven, B]), [uneven, B])
    assert model.predict_physical(pd.DataFrame([{"A": 35, "B": 300}]))["mean"].iloc[0] == pytest.approx(65)


def test_model_with_blocks_predicts_and_optimizes_for_an_average_block():
    model = fit(full_factorial([A, B, C], blocks=2), [A, B, C], block="Block")
    predicted = model.predict_physical(pd.DataFrame([{"A": 50, "B": 500, "C": 1}]))
    assert predicted["mean"].iloc[0] == pytest.approx(100)
    best = optimize_responses(
        {"Y": model}, [ResponseGoal("Y", "maximize", 60, 100, 100)], samples=500, top_n=1
    )
    assert best["A"].iloc[0] == pytest.approx(50, abs=0.1)


@pytest.mark.parametrize("center", [45, 40])
def test_low_and_high_settings_stay_within_typed_limits(center):
    factor = FactorSpec("A", low=30, high=50, center=center)
    design = hadamard_screening([factor, B], center_points=2).design
    assert set(design["A"]) == {30, center, 50}


def test_integer_factor_is_optimized_on_whole_values():
    whole = FactorSpec("A", kind="integer", low=30, high=50)
    model = fit(full_factorial([whole, B]), [whole, B])
    best = optimize_responses({"Y": model}, [ResponseGoal("Y", "target", 60, 77, 100)], samples=500)
    assert (best["A"] % 1 == 0).all()
