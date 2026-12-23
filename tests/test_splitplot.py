"""Facteurs difficiles à changer : résultats publiés, valeurs de R et plans inégaux."""

import numpy as np
import pandas as pd
import pytest

from doe import (
    AnalysisConfig,
    FactorSpec,
    StudyNeeds,
    advise_plan,
    box_behnken_design,
    central_composite_design,
    compute_diagnostics,
    conclude,
    fit_doe_model,
    full_factorial,
    plackett_burman,
    split_plot_design,
    taguchi_design,
)
from doe.designs import code_physical
from doe.plots import main_effects_plot
from doe.splitplot import split_plot_detectable, split_plot_repeats


def corrosion():
    """Barres traitées au four, Box, Hunter et Hunter (2005) : six chauffes, quatre revêtements."""
    temperatures = [360, 370, 380, 380, 370, 360]
    values = [
        [67, 73, 83, 89], [65, 91, 87, 86], [155, 127, 147, 212],
        [108, 100, 90, 153], [140, 142, 121, 150], [33, 8, 46, 54],
    ]  # fmt: skip
    return pd.DataFrame(
        [
            {"WholePlot": plot + 1, "Four": str(temperature), "Revetement": f"C{index + 1}", "Y": value}
            for plot, (temperature, row) in enumerate(zip(temperatures, values))
            for index, value in enumerate(row)
        ]
    )


def pipes():
    """Tubes céramiques, Vining, Kowalski et Montgomery (2005) : deux zones de four difficiles."""
    corners = [
        (-1, -1, [80.40, 71.88, 89.91, 76.87]), (1, -1, [87.48, 84.49, 90.84, 83.61]),
        (-1, 1, [62.99, 49.95, 79.91, 63.23]), (1, 1, [73.06, 66.13, 84.45, 73.29]),
    ]  # fmt: skip
    centers = [
        (-1, 0, [71.87, 71.53, 72.08, 71.58]), (1, 0, [82.34, 82.20, 81.85, 81.85]),
        (0, -1, [80.07, 80.79, 80.20, 79.95]), (0, 1, [68.98, 68.64, 69.24, 69.20]),
    ]  # fmt: skip
    middle = [
        [74.86, 74.22, 74.06, 74.82], [73.60, 73.59, 73.34, 73.76], [75.52, 74.74, 75.00, 74.90],
    ]  # fmt: skip
    square = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
    star = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    plots = [(a, b, square, y) for a, b, y in corners]
    plots += [(a, b, [(0, 0)] * 4, y) for a, b, y in centers]
    plots += [(0, 0, star, [78.56, 68.63, 74.59, 82.52])]
    plots += [(0, 0, [(0, 0)] * 4, y) for y in middle]
    return pd.DataFrame(
        [
            {"WholePlot": index + 1, "A": a, "B": b, "P": p, "Q": q, "Y": value}
            for index, (a, b, settings, y) in enumerate(plots)
            for (p, q), value in zip(settings, y)
        ]
    )


def fit(data, factors, hard, categorical=None, units="coded", **options):
    config = AnalysisConfig(hard_factors=hard, whole_plot_column="WholePlot", **options)
    return fit_doe_model(
        data,
        response="Y",
        factors=factors,
        categorical_factors=categorical,
        config=config,
        model_units=units,
    )


def factors_with(count, hard=1):
    return [
        FactorSpec(f"F{index + 1}", low=10, high=30, hard_to_change=index < hard)
        for index in range(count)
    ]


def grouped(base, factors, wanted=1, **options):
    return split_plot_design(base, factors, **split_plot_repeats(base, factors, wanted), **options)


def test_published_furnace_study_and_its_reversed_conclusion():
    names = ["Four", "Revetement"]
    right = fit(corrosion(), names, ["Four"], names).anova.set_index("Source")
    # Valeurs publiées par Jones et Nachtsheim (2009).
    assert right.loc["Erreur entre réglages difficiles", "Carre_moyen"] == pytest.approx(4813.2, abs=0.1)
    assert right.loc["Erreur entre essais", "Carre_moyen"] == pytest.approx(124.5, abs=0.05)
    assert right["F"].iloc[:3].tolist() == pytest.approx([2.75, 11.48, 4.38], abs=0.006)
    assert right["p"].iloc[:3].tolist() == pytest.approx([0.209, 0.002, 0.024], abs=0.0006)
    # L'analyse ordinaire dit l'inverse : le four compterait et le revêtement non.
    naive = fit_doe_model(corrosion(), response="Y", factors=names, categorical_factors=names)
    assert naive.anova["p"].iloc[:3].tolist() == pytest.approx([0.003, 0.386, 0.852], abs=0.0006)


def test_published_response_surface_with_two_hard_factors():
    result = fit(pipes(), list("ABPQ"), ["A", "B"], include_quadratic=True)
    table = result.coefficients.set_index("Terme")
    # Estimations et erreurs types publiées par Gilmour, Goos et Großmann (2025), tableau 1.
    published = {
        "A": (4.5579, 0.4893), "B": (-6.5592, 0.4893), "P": (-4.9733, 0.0648), "Q": (4.0922, 0.0648),
        "A²": (1.7381, 0.8974), "B²": (-0.5407, 0.8974), "P²": (-2.3864, 0.6059), "Q²": (2.5736, 0.6059),
        "A:B": (0.8431, 0.5993), "A:P": (1.4356, 0.0688), "P:Q": (-1.0394, 0.0688),
    }  # fmt: skip
    for term, (estimate, error) in published.items():
        assert table.loc[term, "Coefficient"] == pytest.approx(estimate, abs=6e-5)
        assert table.loc[term, "Erreur_type"] == pytest.approx(error, abs=6e-5)
    assert result.split_plot.plot_variance == pytest.approx(1.4176, abs=6e-5)
    assert result.split_plot.run_variance == pytest.approx(0.07563, abs=6e-6)
    # Le carré d'un facteur facile dépend ici des deux erreurs (valeurs de R, lmerTest).
    anova = result.anova.set_index("Source")
    assert anova.loc["P²", "DDL_erreur"] == pytest.approx(5.554765, abs=1e-4)
    assert anova.loc["P²", "p"] == pytest.approx(0.0089093, abs=1e-6)


def test_missing_measurements_match_r():
    """Références : R, lmerTest 3 et pbkrtest, degrés de liberté de Kenward-Roger."""
    data = pipes().drop([2, 19, 35])
    anova = fit(data, list("ABPQ"), ["A", "B"], include_quadratic=True).anova.set_index("Source")
    for term, degrees, p in [
        ("A", 5.011350, 2.3649e-4),
        ("P²", 5.759464, 7.76791e-3),
        ("Q²", 6.164843, 5.27482e-3),
        ("A:B", 5.012639, 0.22840533),
    ]:
        assert anova.loc[term, "DDL_erreur"] == pytest.approx(degrees, abs=1e-3)
        assert anova.loc[term, "p"] == pytest.approx(p, rel=1e-3)

    names = ["Four", "Revetement"]
    result = fit(corrosion().drop([1, 10]), names, ["Four"], names)
    assert result.split_plot.plot_variance == pytest.approx(1029.26582, rel=1e-5)
    assert result.split_plot.run_variance == pytest.approx(104.32132, rel=1e-5)
    # Termes à plusieurs colonnes : test F complet de Kenward-Roger.
    rows = result.anova.set_index("Source")
    assert rows["F"].iloc[:3].tolist() == pytest.approx([3.32804, 15.06998, 5.65194], rel=1e-5)
    assert rows["p"].iloc[:3].tolist() == pytest.approx([0.1731924, 0.0019255, 0.0192027], rel=1e-4)


def test_the_unit_of_the_response_changes_nothing():
    data = pipes()
    small = data.assign(Y=data["Y"] * 1e-6)
    first, second = (
        fit(frame, list("ABPQ"), ["A", "B"], include_quadratic=True).anova["p"] for frame in (data, small)
    )
    np.testing.assert_allclose(first, second, rtol=1e-6)


def test_surface_with_two_hard_factors_is_the_published_plan():
    factors = factors_with(4, hard=2)
    result = grouped(central_composite_design(factors, center_points=5), factors)
    ours = result.coded_design[["F1", "F2", "F3", "F4"]].astype(float)
    published = pipes()[["A", "B", "P", "Q"]].astype(float).set_axis(ours.columns, axis=1)
    pd.testing.assert_series_equal(
        ours.value_counts().sort_index(), published.value_counts().sort_index()
    )
    assert result.metadata["whole_plots"] == 12
    assert (result.design.groupby("WholePlot")[["F1", "F2"]].nunique() == 1).all().all()


@pytest.mark.parametrize(
    ("make", "count", "quadratic"),
    [
        (lambda f: full_factorial(f, center_points=3), 3, False),
        (lambda f: central_composite_design(f, center_points=5), 3, True),
        (lambda f: central_composite_design(f, center_points=5, alpha_mode="rotatable"), 3, True),
        (lambda f: box_behnken_design(f, center_points=3), 4, True),
        (lambda f: taguchi_design(f, "L9"), 3, False),
        (lambda f: plackett_burman(f), 7, False),
    ],
)
def test_every_grouped_plan_can_be_analysed(make, count, quadratic):
    factors = factors_with(count)
    names = [factor.name for factor in factors]
    result = grouped(make(factors), factors)
    assert (result.design.groupby("WholePlot")["F1"].nunique() == 1).all()
    assert result.design.groupby("WholePlot").size().min() >= 2
    assert result.design["StdOrder"].is_unique
    data = code_physical(result.design, factors)
    rng = np.random.default_rng(1)
    noise = rng.normal(size=result.metadata["whole_plots"])[data["WholePlot"] - 1]
    data["Y"] = 10 + 5 * data["F2"] + noise + rng.normal(0, 0.3, len(data))
    analysis = fit(data, names, ["F1"], include_quadratic=quadratic, include_interactions=count < 5)
    table = analysis.anova.set_index("Source")
    assert table.loc["F2", "p"] < 0.001
    assert table.loc["F1", "DDL_erreur"] < table.loc["F2", "DDL_erreur"]
    assert conclude(analysis, compute_diagnostics(analysis)).ranking[0] == "F2"


def test_curvature_of_grouped_centers_uses_the_error_between_settings():
    factors = factors_with(3)
    data = grouped(full_factorial(factors, center_points=4), factors, 3).coded_design
    data["Y"] = np.random.default_rng(0).normal(size=len(data))
    row = fit(data, ["F1", "F2", "F3"], ["F1"]).anova.set_index("Source").loc["Courbure (points centraux)"]
    # Neuf groupes, trois réglages distincts : six degrés de liberté, et non ceux des essais.
    assert row["DDL_erreur"] == pytest.approx(6)


def test_blocks_receive_whole_repetitions():
    factors = factors_with(3)
    design = split_plot_design(full_factorial(factors), factors, replicates=3, blocks=3)
    assert (design.design["Block"] == design.design["Replicate"]).all()
    data = design.coded_design
    data["Y"] = np.random.default_rng(0).normal(size=24) + 5 * data["Block"]
    result = fit(data, ["F1", "F2", "F3"], ["F1"], block_column="Block")
    assert result.split_plot.whole_df == 2
    with pytest.raises(ValueError, match="répétitions entières"):
        split_plot_design(full_factorial(factors), factors, replicates=3, blocks=2)
    with pytest.raises(ValueError, match="pas assez de groupes"):
        split_plot_design(full_factorial(factors), factors, replicates=2, blocks=2)


def test_without_repeated_settings_only_the_easy_factors_are_tested():
    data = split_plot_design(full_factorial(factors_with(3)), factors_with(3)).coded_design
    data = data[data["Replicate"] == 1]
    data["Y"] = 3 * data["F2"] + np.random.default_rng(0).normal(size=8)
    result = fit(data, ["F1", "F2", "F3"], ["F1"], include_interactions=False)
    table = result.anova.set_index("Source")
    assert np.isnan(table.loc["F1", "p"])
    assert table.loc["F2", "p"] < 0.05
    assert any("Aucune conclusion fiable" in text for text in result.warnings)


def false_alarms(design, factors, missing, quadratic, trials=120):
    names = [factor.name for factor in factors]
    data = code_physical(design.design, factors)
    count = np.zeros(2)
    for seed in range(trials):
        rng = np.random.default_rng(seed)
        plots = rng.normal(size=data["WholePlot"].max())[data["WholePlot"] - 1]
        frame = data.assign(Y=plots + rng.normal(size=len(data)))
        frame = frame.drop(rng.choice(len(frame), missing, replace=False))
        naive = AnalysisConfig(include_quadratic=quadratic)
        count += [
            fit(frame, names, ["F1"], include_quadratic=quadratic).anova["p"].iloc[0] <= 0.05,
            fit_doe_model(frame, response="Y", factors=names, config=naive, model_units="coded")
            .anova["p"].iloc[0] <= 0.05,
        ]  # fmt: skip
    return count / trials


def test_uneven_plans_keep_false_alarms_under_control():
    factors = factors_with(3)
    uneven = split_plot_design(full_factorial(factors), factors, replicates=3)
    surface = grouped(central_composite_design(factors, center_points=3), factors)
    for design, missing, quadratic in ((uneven, 2, False), (surface, 0, True)):
        right, naive = false_alarms(design, factors, missing, quadratic)
        assert right < 0.11
        assert naive > 0.15


def test_visible_effect_is_larger_for_the_hard_factor_and_matches_simulation():
    factors = factors_with(3)
    design = split_plot_design(full_factorial(factors), factors, replicates=3)
    ratios = split_plot_detectable(design, factors, AnalysisConfig())
    assert ratios["F1"] > 2 * ratios["F2"]
    data = design.coded_design
    seen = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        plots = rng.normal(size=6)[data["WholePlot"] - 1]
        frame = data.assign(Y=ratios["F1"] / 2 * data["F1"] + plots + rng.normal(size=24))
        seen += fit(frame, ["F1", "F2", "F3"], ["F1"]).anova["p"].iloc[0] <= 0.05
    assert seen / 200 == pytest.approx(0.80, abs=0.09)


def test_a_shift_between_groups_is_not_reported_as_a_suspect_run():
    factors = factors_with(3)
    data = split_plot_design(full_factorial(factors), factors, replicates=3, seed=1).coded_design
    rng = np.random.default_rng(4)
    data["Y"] = 20.0 * rng.normal(size=6)[data["WholePlot"] - 1] + rng.normal(size=24)
    wrong = data.copy()
    wrong.loc[7, "Y"] += 15
    names = ["F1", "F2", "F3"]
    clean, spoiled = (fit(frame, names, ["F1"]) for frame in (data, wrong))
    assert not any("dépendre de l'ordre" in text for text in compute_diagnostics(clean).messages)
    # Une vraie erreur de mesure reste visible malgré le décalage, bien plus grand, entre groupes.
    suspects = compute_diagnostics(spoiled).influence["Residu_standardise"].abs()
    assert suspects.idxmax() == 7


def test_optimum_search_accepts_a_hard_factor():
    factors = factors_with(3)
    advice = advise_plan(factors, StudyNeeds("regler"))
    assert advice.best.title == "Plan composite centré"
    assert advice.best.design.metadata["split_plot"]
    assert advice.best.detectable_hard > advice.best.detectable
    assert any("réglage difficile se voit moins bien" in note for note in advice.notes)


def test_wanted_effect_also_counts_for_the_hard_factor():
    needs = StudyNeeds(smallest_effect=2.0, usual_variation=1.0)
    best = advise_plan(factors_with(3), needs).best
    assert max(best.detectable, best.detectable_hard) <= 2.0


def test_simulation_ignores_hard_factors_and_all_hard_is_explained():
    advice = advise_plan(factors_with(3), StudyNeeds(simulation=True))
    assert not advice.best.design.metadata.get("split_plot")
    assert "aucun réglage n'est difficile" in advice.notes[0]
    with pytest.raises(ValueError, match="Tous vos facteurs"):
        advise_plan(factors_with(2, hard=2))


def test_error_bars_follow_the_error_of_each_factor():
    factors = factors_with(2)
    design = split_plot_design(full_factorial(factors), factors, replicates=4)
    rng = np.random.default_rng(2)
    noise = 3 * rng.normal(size=8)[design.design["WholePlot"] - 1] + rng.normal(size=16)
    result = fit(design.coded_design.assign(Y=noise), ["F1", "F2"], ["F1"])
    figure = main_effects_plot(
        design.design.assign(Y=noise), ["F1", "F2"], "Y", model_result=result
    )
    hard, easy = (np.asarray(figure.data[index].error_y.array, dtype=float) for index in (0, 1))
    assert np.isfinite(hard).all()
    assert hard.min() > easy.max()
