import numpy as np
import pandas as pd
import pytest

from doe.advisor import StudyNeeds, advise_plan
from doe.designs import (
    FactorSpec,
    box_behnken_design,
    central_composite_design,
    hadamard_screening,
    taguchi_array,
    taguchi_design,
)
from doe.validation import two_level_orthogonality_metrics, validate_design


def quantitative_factors(count: int):
    return [FactorSpec(f"X{i+1}", low=0.0, high=10.0, center=5.0) for i in range(count)]


def test_hadamard_screening_is_balanced_and_orthogonal():
    design = hadamard_screening(quantitative_factors(7), runs=8, randomize=False)
    metrics = two_level_orthogonality_metrics(design.coded_design)
    assert metrics["balanced"]
    assert metrics["orthogonal"]
    assert metrics["max_cross_product"] == 0.0


@pytest.mark.parametrize("name", ["L4", "L8", "L16"])
def test_two_level_taguchi_arrays_are_orthogonal(name):
    array = taguchi_array(name)
    frame = pd.DataFrame(array)
    metrics = two_level_orthogonality_metrics(frame)
    assert metrics["balanced"]
    assert metrics["orthogonal"]


@pytest.mark.parametrize("name", ["L9", "L27"])
def test_three_level_taguchi_arrays_are_pairwise_balanced(name):
    array = taguchi_array(name)
    validation = validate_design(pd.DataFrame(array), require_pairwise_balance=True)
    assert validation.is_valid, validation.errors


def test_l18_mixed_array_is_pairwise_balanced():
    array = taguchi_array("L18")
    validation = validate_design(pd.DataFrame(array), require_pairwise_balance=True)
    assert validation.is_valid, validation.errors


def test_taguchi_design_maps_levels():
    factors = [
        FactorSpec("A", low=10, high=20),
        FactorSpec("B", kind="categorical", low="PP", high="ABS", levels=["PP", "ABS"]),
        FactorSpec("C", low=1, high=3),
    ]
    design = taguchi_design(factors, "L4", randomize=False)
    assert set(design.design["A"]) == {10, 20}
    assert set(design.design["B"]) == {"PP", "ABS"}
    assert len(design.design) == 4


def test_box_behnken_requires_three_factors():
    with pytest.raises(ValueError, match="minimum trois"):
        box_behnken_design(quantitative_factors(2))


def test_ccd_dimensions_and_center_points():
    design = central_composite_design(
        quantitative_factors(3), center_points=4, randomize=False
    )
    assert len(design.design) == 2**3 + 2 * 3 + 4
    factor_columns = ["X1", "X2", "X3"]
    centers = np.isclose(design.coded_design[factor_columns].to_numpy(), 0).all(axis=1)
    assert centers.sum() == 4


def test_full_factorial_accepts_custom_quantitative_levels():
    from doe.designs import full_factorial

    factors = [
        FactorSpec("Température", low=30, high=50, levels=[30, 40, 50]),
        FactorSpec("Matière", kind="categorical", low="PP", high="ABS", levels=["PP", "ABS"]),
    ]
    design = full_factorial(factors, randomize=False)
    assert len(design.design) == 6
    assert set(design.design["Température"]) == {30, 40, 50}


@pytest.mark.parametrize("levels", [[3], [3, 2], [3] * 7, [3] * 7 + [2]])
def test_taguchi_l18_never_drops_a_level(levels):
    specs = [
        FactorSpec(f"F{i}", kind="categorical", low="a", high="abc"[n - 1], levels=list("abc"[:n]))
        for i, n in enumerate(levels)
    ]
    design = taguchi_design(specs, "L18").design
    for item in specs:
        assert set(design[item.name]) == set(item.levels)


def test_taguchi_l18_refuses_eight_three_level_factors():
    specs = [FactorSpec(f"F{i}", kind="categorical", low="a", high="c", levels=list("abc")) for i in range(8)]
    with pytest.raises(ValueError, match="deux niveaux"):
        taguchi_design(specs, "L18")


@pytest.mark.parametrize("goal", ["comprendre", "regler"])
@pytest.mark.parametrize("choices", [(0, 2), (0, 3), (0, 0, 3), (2, 3), (3, 3)])
def test_a_simulation_plan_never_repeats_a_calculation(choices, goal):
    factors = [
        FactorSpec(f"F{i}", levels=list("ABC"[:n]), kind="categorical") if n else FactorSpec(f"F{i}", low=10.0, high=20.0)
        for i, n in enumerate(choices)
    ]
    advice = advise_plan(factors, StudyNeeds(goal=goal, simulation=True))
    for option in [advice.best, *(option for _, option in advice.alternatives)]:
        assert not option.design.design[[factor.name for factor in factors]].duplicated().any()
