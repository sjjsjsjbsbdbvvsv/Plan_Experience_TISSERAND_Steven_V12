"""Plans ajoutés dans la V13 : criblage, parcelles divisées, D-optimal, mélange."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from doe import (
    FactorSpec,
    LinearConstraint,
    alias_structure,
    d_optimal_design,
    definitive_screening,
    fold_over,
    fractional_factorial,
    full_factorial,
    mixture_design,
    plackett_burman,
    split_plot_design,
    taguchi_design,
)
from doe.modeling import AnalysisConfig
from doe.splitplot import setting_changes


def quantitative(count, hard=0):
    return [
        FactorSpec(f"F{index + 1}", low=10, high=30, hard_to_change=index < hard)
        for index in range(count)
    ]


def coded_matrix(result, factors):
    return result.coded_design[[factor.name for factor in factors]].to_numpy(dtype=float)


@pytest.mark.parametrize(
    ("count", "runs", "resolution"),
    [(3, 4, 3), (4, 8, 4), (5, 16, 5), (6, 16, 4), (7, 8, 3), (7, 64, 7), (8, 16, 4), (15, 16, 3)],
)
def test_fraction_is_orthogonal_with_the_expected_resolution(count, runs, resolution):
    factors = quantitative(count)
    result = fractional_factorial(factors, runs=runs)
    matrix = coded_matrix(result, factors)
    np.testing.assert_allclose(matrix.T @ matrix, runs * np.eye(count))
    # La résolution est la longueur du plus petit produit de colonnes constant.
    shortest = next(
        size
        for size in range(1, count + 1)
        if any(
            abs(matrix[:, list(columns)].prod(axis=1).sum()) == runs
            for columns in combinations(range(count), size)
        )
    )
    assert shortest == resolution == result.metadata["resolution"]


@pytest.mark.parametrize("runs", [12, 20, 24, 44, 48])
def test_plackett_burman_is_orthogonal(runs):
    factors = quantitative(min(runs - 1, 11))
    matrix = coded_matrix(plackett_burman(factors, runs=runs), factors)
    assert len(matrix) == runs
    np.testing.assert_allclose(matrix.sum(axis=0), 0)
    np.testing.assert_allclose(matrix.T @ matrix, runs * np.eye(len(factors)))


@pytest.mark.parametrize("count", [4, 5, 7])
def test_definitive_screening_separates_main_effects_from_second_order(count):
    factors = quantitative(count)
    matrix = coded_matrix(definitive_screening(factors), factors)
    assert set(np.unique(matrix)) == {-1, 0, 1}
    second_order = np.column_stack(
        [matrix[:, i] * matrix[:, j] for i in range(count) for j in range(i, count)]
    )
    np.testing.assert_allclose(matrix.T @ second_order, 0, atol=1e-12)


def test_fold_over_frees_main_effects_from_interactions():
    factors = quantitative(7)
    fraction = fractional_factorial(factors, runs=8)
    doubled = coded_matrix(fold_over(fraction, factors), factors)
    pairs = np.column_stack([doubled[:, i] * doubled[:, j] for i, j in combinations(range(7), 2)])
    assert len(doubled) == 16
    np.testing.assert_allclose(doubled.T @ pairs, 0)
    first = alias_structure(fraction.coded_design[[factor.name for factor in factors]])
    assert not first.empty


def test_split_plot_changes_the_hard_factor_only_between_plots():
    factors = quantitative(4, hard=1)
    result = split_plot_design(full_factorial(factors), factors, replicates=3, seed=4)
    design = result.design
    assert len(design) == 48
    assert design["WholePlot"].nunique() == 6
    assert (design.groupby("WholePlot")["F1"].nunique() == 1).all()
    assert (design.groupby("WholePlot").size() == 8).all()
    assert setting_changes(design, "F1") <= 5
    assert design["StdOrder"].is_unique
    # Chaque répétition reste un plan complet.
    assert (design.groupby([factor.name for factor in factors]).size() == 3).all()


@pytest.mark.parametrize(
    ("make", "replicates", "message"),
    [
        (lambda f: full_factorial(f), 1, "au moins deux fois"),
    ],
)
def test_split_plot_refuses_what_it_cannot_analyse(make, replicates, message):
    factors = quantitative(4, hard=1)
    with pytest.raises(ValueError, match=message):
        split_plot_design(make(factors), factors, replicates=replicates)


def test_split_plot_refuses_a_plan_with_nothing_to_group():
    factors = quantitative(4, hard=2)
    with pytest.raises(ValueError, match="rien à regrouper"):
        split_plot_design(taguchi_design(factors, "L9"), factors)


def test_d_optimal_finds_the_orthogonal_design_when_it_exists():
    result = d_optimal_design(quantitative(4), 16)
    assert result.metadata["d_efficiency"] == pytest.approx(1.0)


def test_d_optimal_respects_limits_and_forbidden_settings():
    factors = [
        FactorSpec("Pression", low=50, high=150),
        FactorSpec("Vitesse", low=20, high=100),
        FactorSpec("Matière", kind="categorical", levels=["PP", "ABS", "PA66"]),
    ]
    result = d_optimal_design(
        factors,
        18,
        config=AnalysisConfig(include_quadratic=True),
        constraints=[LinearConstraint({"Pression": 1, "Vitesse": 1}, upper=200)],
        forbidden=[{"Matière": "PA66", "Vitesse": 20}],
    )
    design = result.design
    assert len(design) == 18
    assert (design["Pression"] + design["Vitesse"] <= 200).all()
    assert not ((design["Matière"] == "PA66") & (design["Vitesse"] == 20)).any()
    assert set(design["Matière"]) == {"PP", "ABS", "PA66"}


def test_d_optimal_refuses_too_few_runs():
    with pytest.raises(ValueError, match="au moins 11 essais"):
        d_optimal_design(quantitative(4), 10)


def proportions(*bounds):
    return [FactorSpec(f"C{i + 1}", low=low, high=high) for i, (low, high) in enumerate(bounds)]


@pytest.mark.parametrize(("kind", "count"), [("lattice", 6), ("centroid", 7)])
def test_simplex_designs(kind, count):
    components = proportions((0, 1), (0, 1), (0, 1))
    design = mixture_design(components, kind=kind, interior_points=False).design
    values = design[["C1", "C2", "C3"]].to_numpy()
    assert len(design) == count
    np.testing.assert_allclose(values.sum(axis=1), 1)


def test_extreme_vertices_stay_inside_the_limits():
    components = proportions((0.2, 0.6), (0.1, 0.5), (0.1, 0.4))
    design = mixture_design(components, kind="vertices").design
    values = design[["C1", "C2", "C3"]].to_numpy()
    np.testing.assert_allclose(values.sum(axis=1), 1)
    assert (values >= np.array([0.2, 0.1, 0.1]) - 1e-9).all()
    assert (values <= np.array([0.6, 0.5, 0.4]) + 1e-9).all()
    rows = pd.DataFrame(values).round(6).to_numpy().tolist()
    for vertex in ([0.6, 0.1, 0.3], [0.6, 0.3, 0.1], [0.4, 0.5, 0.1], [0.2, 0.5, 0.3], [0.2, 0.4, 0.4], [0.5, 0.1, 0.4]):
        assert vertex in rows


def test_mixture_refuses_impossible_limits():
    with pytest.raises(ValueError, match="somme vaut 1"):
        mixture_design(proportions((0.5, 0.9), (0.6, 0.9)))
