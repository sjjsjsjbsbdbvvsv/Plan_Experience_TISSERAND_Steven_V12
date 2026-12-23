"""Interactions : nettes, non visibles ou impossibles à dire."""

import numpy as np
import pandas as pd
import pytest

from doe import (
    AnalysisConfig,
    FactorSpec,
    analyze_interactions,
    fit_doe_model,
    fractional_factorial,
    full_factorial,
    interaction_table,
    replicate_design,
    select_terms,
    taguchi_design,
)
from doe.interactions import CLEAR, NOT_SEEN, UNKNOWN
from doe.plots import interaction_matrix

NAMES = ["A", "B", "C", "D"]


def analyse(design, factors, response, noise=0.2, choose=fit_doe_model, **config):
    data = design.coded_design.copy()
    data["Y"] = response(data) + np.random.default_rng(5).normal(0, noise, len(data))
    return choose(
        data,
        response="Y",
        factors=[factor.name for factor in factors],
        categorical_factors=[factor.name for factor in factors if factor.kind == "categorical"],
        config=AnalysisConfig(**config),
        model_units="coded",
        factor_metadata={
            factor.name: {"low": factor.low, "high": factor.high, "levels": factor.levels}
            for factor in factors
        },
    )


def specs(count):
    return [FactorSpec(name, low=10, high=20) for name in NAMES[:count]]


def by_pair(result):
    return {(answer.first, answer.second): answer for answer in analyze_interactions(result)}


@pytest.mark.parametrize("choose", [fit_doe_model, select_terms])
def test_each_pair_gets_the_right_answer(choose):
    factors = specs(3)
    design = replicate_design(full_factorial(factors), 2)
    result = analyse(
        design, factors, lambda d: 5 * d["A"] + d["B"] + 3 * d["A"] * d["B"] + d["C"], choose=choose
    )
    answers = by_pair(result)
    crossed = answers["A", "B"]
    assert crossed.status == CLEAR
    assert crossed.amplitude == pytest.approx(6, abs=0.4)
    assert crossed.crossing
    # Une paire retirée du modèle est quand même testée avant d'être déclarée sans interaction.
    for pair in (("A", "C"), ("B", "C")):
        assert answers[pair].status == NOT_SEEN
        assert 0 < answers[pair].at_most < 1
    figure = interaction_matrix(list(answers.values()), "Y")
    assert sum(shape.type == "rect" for shape in figure.layout.shapes) == 2
    assert len(interaction_table(list(answers.values()))) == 3


def test_interaction_without_crossing_is_described_as_such():
    factors = specs(2)
    design = replicate_design(full_factorial(factors), 3)
    result = analyse(design, factors, lambda d: 5 * d["A"] + 6 * d["B"] + 2 * d["A"] * d["B"])
    answer = by_pair(result)["A", "B"]
    assert answer.status == CLEAR and not answer.crossing
    assert "ne se croisent pas" in answer.message


def test_confounded_pairs_are_never_presented_as_a_conclusion():
    factors = specs(4)
    design = replicate_design(fractional_factorial(factors, runs=8), 2)
    # A × B est énorme, mais ce plan ne peut pas le distinguer de C × D.
    answers = by_pair(analyse(design, factors, lambda d: 9 * d["A"] * d["B"]))
    assert {answer.status for answer in answers.values()} == {UNKNOWN}
    assert "C × D" in answers["A", "B"].message
    assert answers["A", "B"].lines is None
    interaction_matrix(list(answers.values()), "Y")


def test_small_orthogonal_table_cannot_tell():
    factors = specs(3)
    result = analyse(taguchi_design(factors, "L4"), factors, lambda d: d["A"])
    assert {answer.status for answer in by_pair(result).values()} == {UNKNOWN}


def test_unreplicated_plan_uses_lenth_or_admits_it_cannot_tell():
    four = specs(4)
    everything = [
        tuple(name for index, name in enumerate(NAMES) if mask >> index & 1) for mask in range(1, 16)
    ]
    result = analyse(
        full_factorial(four), four, lambda d: 4 * d["A"] * d["C"], terms=everything
    )
    answers = by_pair(result)
    assert answers["A", "C"].status == CLEAR
    assert answers["B", "D"].status == NOT_SEEN
    two = specs(2)
    single = by_pair(analyse(full_factorial(two), two, lambda d: d["A"] * d["B"]))
    assert single["A", "B"].status == UNKNOWN
    assert "répétés" in single["A", "B"].message


def test_category_by_setting_interaction():
    factors = [
        FactorSpec("A", low=10, high=20),
        FactorSpec("M", kind="categorical", levels=["ABS", "PA", "PP"]),
        FactorSpec("B", low=0, high=1),
    ]
    design = replicate_design(full_factorial(factors), 3)
    slopes = {"ABS": 3, "PA": 0, "PP": -3}
    data = design.design.copy()
    middle = (data["A"] - 15) / 5
    data["Y"] = 50 + middle * data["M"].map(slopes) + np.random.default_rng(1).normal(0, 0.3, len(data))
    result = fit_doe_model(
        data, response="Y", factors=["A", "M", "B"], categorical_factors=["M"]
    )
    answers = by_pair(result)
    assert answers["A", "M"].status == CLEAR
    assert answers["A", "M"].crossing
    assert answers["M", "B"].status == NOT_SEEN
    interaction_matrix(list(answers.values()), "Y")


def test_simulation_compares_the_interaction_with_the_model_error():
    factors = specs(3)
    design = full_factorial(factors)
    result = analyse(
        design,
        factors,
        lambda d: 5 * d["A"] + 2 * d["A"] * d["B"] + 0.05 * d["A"] * d["B"] * d["C"],
        noise=0,
        deterministic=True,
    )
    answers = by_pair(result)
    assert answers["A", "B"].status == CLEAR
    assert answers["A", "C"].status == NOT_SEEN


def test_false_alarms_stay_near_the_chosen_risk():
    factors = specs(3)
    design = replicate_design(full_factorial(factors), 2)
    rng = np.random.default_rng(9)
    alarms = []
    for _ in range(80):
        data = design.coded_design.copy()
        data["Y"] = rng.normal(size=len(data))
        result = fit_doe_model(data, response="Y", factors=NAMES[:3], model_units="coded",
                               factor_metadata={n: {"low": 0.0, "high": 1.0} for n in NAMES[:3]})
        alarms += [answer.status == CLEAR for answer in analyze_interactions(result)]
    assert 0.01 < np.mean(alarms) < 0.10


def test_blocks_and_missing_measurements_are_accepted():
    factors = specs(3)
    design = replicate_design(full_factorial(factors), 2)
    data = design.coded_design.copy()
    data["Lot"] = data["Replicate"]
    data["Y"] = 4 * data["A"] * data["B"] + 10 * data["Lot"] + np.random.default_rng(3).normal(0, 0.2, 16)
    data.loc[2, "Y"] = np.nan
    result = fit_doe_model(
        data,
        response="Y",
        factors=NAMES[:3],
        config=AnalysisConfig(block_column="Lot"),
        model_units="coded",
        factor_metadata={name: {"low": 0.0, "high": 1.0} for name in NAMES[:3]},
    )
    table = pd.Series({pair: answer.status for pair, answer in by_pair(result).items()})
    assert table["A", "B"] == CLEAR
    assert (table.drop(("A", "B")) == NOT_SEEN).all()


def _cores(order):
    """Une épaisseur et trois cœurs, deux d'entre eux presque confondus."""
    # Dans le plan codé, les cœurs valent -1, 0 et 1.
    factors = [
        FactorSpec("Épaisseur", low=20, high=60),
        FactorSpec("Cœur", kind="categorical", levels=["Carré", "Hexagone", "Plein"]),
    ]
    design = replicate_design(full_factorial(factors), 3)

    def answer(data):
        x, core = data["Épaisseur"].astype(float), data["Cœur"]
        gap = np.where(core == 0, order * x, 0.0)
        return 100 - 30 * x + gap + np.where(core == 1, -40 + 25 * x, 0.0)

    return by_pair(analyse(design, factors, answer))["Épaisseur", "Cœur"]


def test_nearly_identical_lines_do_not_change_the_choice():
    close = _cores(order=1.0)
    assert close.status == CLEAR and not close.crossing
    assert "trop petit pour changer le choix" in close.message
    wide = _cores(order=20.0)
    assert wide.crossing
    assert "le meilleur réglage de l'un change" in wide.message
