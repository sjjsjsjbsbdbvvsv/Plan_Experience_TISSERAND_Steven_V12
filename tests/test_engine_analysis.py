"""Analyse V13, comparée à des calculs indépendants ou à des réponses connues."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.power import TTestIndPower

from doe import (
    AnalysisConfig,
    FactorSpec,
    ResponseGoal,
    box_cox,
    compute_diagnostics,
    definitive_screening,
    detectable_effect,
    fit_doe_model,
    fractional_factorial,
    full_factorial,
    lenth_analysis,
    mixture_design,
    optimize_responses,
    replicates_needed,
    response_table,
    select_terms,
    signal_to_noise,
    split_plot_design,
    summarize_replicates,
    two_level_power,
    verification_errors,
)
from doe.plots import influence_plot, pareto_standardized_effects

NAMES = ["A", "B", "C", "D"]


def two_level(count=4, **options):
    factors = [FactorSpec(name, low=-1, high=1, **options) for name in NAMES[:count]]
    return factors, full_factorial(factors, seed=3).coded_design


def fit(data, factors, **config):
    return fit_doe_model(
        data, response="Y", factors=factors, config=AnalysisConfig(**config), model_units="coded"
    )


def p_values(result):
    return result.anova.set_index("Source")["p"]


def test_aliased_terms_are_reported_not_silently_mixed():
    factors = [FactorSpec(name, low=-1, high=1) for name in NAMES]
    data = fractional_factorial(factors, runs=8, seed=1).coded_design
    data["Y"] = 5 + 3 * data["A"] + 2 * data["A"] * data["B"]
    result = fit(data, NAMES)
    assert len(result.dropped_terms) == 3
    assert "ne peuvent pas être séparés" in result.warnings[0]
    values = result.coefficients.set_index("Terme")["Coefficient"]
    assert values["A"] == pytest.approx(3)
    assert values["A:B"] == pytest.approx(2)


def test_anova_with_categories_and_unequal_counts_matches_type_three():
    rng = np.random.default_rng(5)
    data = pd.DataFrame({"A": rng.uniform(-1, 1, 30), "M": rng.choice(["x", "y", "z"], 30)})
    data["Y"] = 3 * data["A"] + data["M"].map({"x": 0, "y": 2, "z": 5}) + rng.normal(size=30)
    result = fit_doe_model(data, response="Y", factors=["A", "M"], categorical_factors=["M"])
    reference = anova_lm(smf.ols("Y ~ A * C(M, Sum)", data).fit(), typ=3)
    ours = p_values(result)
    for ours_name, name in (("A", "A"), ("M", "C(M, Sum)"), ("A:M", "A:C(M, Sum)")):
        assert ours[ours_name] == pytest.approx(reference.loc[name, "PR(>F)"], rel=1e-8)


def test_center_points_measure_curvature_without_biasing_the_corners():
    _, data = two_level(3)
    data = pd.concat([data[NAMES[:3]], pd.DataFrame(0.0, index=range(4), columns=NAMES[:3])])
    noise = np.random.default_rng(8).normal(0, 0.1, len(data))
    data["Y"] = 10 + 2 * data["A"] - 4 * data["A"] ** 2 + noise
    result = fit(data, NAMES[:3], include_interactions=False)
    assert result.curvature["p"] < 1e-6
    assert result.curvature["difference"] == pytest.approx(4, abs=0.3)
    corners = data[data["A"] != 0]["Y"].mean()
    assert result.coefficients["Coefficient"].iloc[0] == pytest.approx(corners)


def split_plot_data(seed, plot_error=2.0, effect=0.0):
    factors = [
        FactorSpec("A", low=-1, high=1, hard_to_change=True),
        FactorSpec("B", low=-1, high=1),
        FactorSpec("C", low=-1, high=1),
    ]
    data = split_plot_design(full_factorial(factors), factors, replicates=3, seed=seed).coded_design
    rng = np.random.default_rng(seed)
    data["Y"] = (
        20
        + effect * data["A"]
        + 1.5 * data["B"]
        + rng.normal(0, plot_error, 6)[data["WholePlot"] - 1]
        + rng.normal(0, 0.5, len(data))
    )
    return data


def test_split_plot_matches_the_mixed_model():
    data = split_plot_data(11)
    result = fit(data, ["A", "B", "C"], hard_factors=["A"], whole_plot_column="WholePlot")
    mixed = smf.mixedlm("Y ~ (A + B + C)**2", data, groups=data["WholePlot"]).fit(reml=True)
    ours = result.coefficients.set_index("Terme")
    for term in ("Intercept", "A", "B", "C", "A:B", "A:C", "B:C"):
        assert ours.loc[term, "Coefficient"] == pytest.approx(mixed.fe_params[term])
        assert ours.loc[term, "Erreur_type"] == pytest.approx(mixed.bse_fe[term], rel=1e-3)
    assert result.split_plot.plot_variance == pytest.approx(mixed.cov_re.iloc[0, 0], rel=1e-3)
    prediction = result.predict(pd.DataFrame({"A": [1.0], "B": [1.0], "C": [1.0]}))
    vector = np.array([[1.0, 1, 1, 1, 1, 1, 1]])
    names = ["Intercept", "A", "B", "C", "A:B", "A:C", "B:C"]
    covariance = mixed.cov_params().loc[names, names].to_numpy()
    assert prediction["mean_se"][0] == pytest.approx(
        np.sqrt((vector @ covariance @ vector.T).item()), rel=1e-3
    )


def test_split_plot_keeps_false_alarms_under_control():
    right = naive = 0
    for seed in range(150):
        data = split_plot_data(seed)
        right += p_values(
            fit(data, ["A", "B", "C"], hard_factors=["A"], whole_plot_column="WholePlot")
        )["A"] <= 0.05
        naive += p_values(fit(data, ["A", "B", "C"]))["A"] <= 0.05
    assert right / 150 < 0.11
    assert naive / 150 > 0.2


def test_log_transform_predicts_in_the_original_unit():
    _, data = two_level(3)
    data["Y"] = np.exp(2 + 0.5 * data["A"] - 0.3 * data["B"]) * np.exp(
        np.random.default_rng(2).normal(0, 0.01, 8)
    )
    result = fit(data, NAMES[:3], include_interactions=False, transform="log")
    prediction = result.predict(pd.DataFrame({"A": [1.0], "B": [-1.0], "C": [0.0]})).iloc[0]
    assert prediction["mean"] == pytest.approx(np.exp(2.8), rel=0.02)
    assert prediction["obs_ci_lower"] < prediction["mean"] < prediction["obs_ci_upper"]


def test_box_cox_recommends_the_log_and_matches_scipy():
    rng = np.random.default_rng(12)
    data = pd.DataFrame({"A": np.tile([-1.0, 1.0], 20)})
    data["Y"] = np.exp(3 + 0.8 * data["A"] + rng.normal(0, 0.3, 40))
    found = box_cox(fit(data, ["A"]))
    assert found.recommended == "log"
    assert found.low < 0 < found.high < 1
    # Sans facteur utile, la méthode revient à celle de scipy sur l'échantillon.
    alone = fit(data, ["A"], terms=[])
    assert box_cox(alone).best == pytest.approx(stats.boxcox(data["Y"])[1], abs=0.006)


def test_lenth_matches_a_hand_calculation():
    # Médiane 2 : seuil 7,5, on écarte 20. Médiane restante 1,75 : PSE = 2,625.
    result = lenth_analysis({"a": 20, "b": 1, "c": -2, "d": 1.5, "e": 3, "f": 2, "g": -0.5})
    assert result.pseudo_error == pytest.approx(2.625)
    assert result.margin == pytest.approx(stats.t.ppf(0.975, 7 / 3) * 2.625)
    assert result.is_significant("a") and not result.is_significant("e")


def test_unreplicated_factorial_uses_lenth_then_selects_terms():
    _, data = two_level(4)
    noise = np.random.default_rng(6).normal(0, 0.4, 16)
    data["Y"] = 50 + 6 * data["A"] - 4 * data["C"] + 5 * data["A"] * data["C"] + noise
    terms = [term for size in range(1, 5) for term in combinations(NAMES, size)]
    full = fit(data, NAMES, terms=terms)
    assert set(full.lenth.effects.query("Important")["Terme"]) == {"A", "C", "A:C"}
    pareto_standardized_effects(full)
    chosen = select_terms(
        data, response="Y", factors=NAMES, config=AnalysisConfig(terms=terms), model_units="coded"
    )
    assert chosen.terms == [("A",), ("C",), ("A", "C")]
    assert "confirmez" in chosen.warnings[-1]


def test_selection_keeps_the_hierarchy():
    data = pd.concat([two_level(2)[1]] * 3, ignore_index=True)
    data["Y"] = 5 * data["A"] * data["B"] + np.random.default_rng(1).normal(0, 0.1, 12)
    result = select_terms(data, response="Y", factors=["A", "B"], model_units="coded")
    assert result.terms == [("A",), ("B",), ("A", "B")]


@pytest.mark.parametrize("effect", [0.8, 1.5])
def test_power_matches_the_two_sample_t_test(effect):
    ours = two_level_power(effect, 1.0, base_runs=4, replicates=5, model_terms=1)
    assert ours == pytest.approx(TTestIndPower().power(effect, nobs1=10, alpha=0.05))


def test_power_helpers_agree():
    needed = replicates_needed(1.0, 1.0, base_runs=8, model_terms=6, power=0.9)
    options = {"base_runs": 8, "model_terms": 6}
    assert two_level_power(1.0, 1.0, replicates=needed, **options) >= 0.9
    assert two_level_power(1.0, 1.0, replicates=needed - 1, **options) < 0.9
    smallest = detectable_effect(2.0, replicates=3, power=0.85, **options)
    assert two_level_power(smallest, 2.0, replicates=3, **options) == pytest.approx(0.85)
    assert np.isnan(two_level_power(1.0, 1.0, base_runs=4, model_terms=3))


def test_prediction_interval_covers_the_mean_of_three_confirmation_runs():
    _, data = two_level(3)
    rng = np.random.default_rng(21)
    setting = pd.DataFrame({"A": [1.0], "B": [0.5], "C": [-1.0]})
    inside = 0
    for _ in range(400):
        data["Y"] = 10 + 2 * data["A"] + data["B"] + rng.normal(size=8)
        interval = fit(data, NAMES[:3], include_interactions=False).predict_physical(
            setting, future_n=3
        ).iloc[0]
        observed = 12.5 + rng.normal(size=3).mean()
        inside += interval["obs_ci_lower"] <= observed <= interval["obs_ci_upper"]
    assert 0.91 < inside / 400 < 0.985


def test_signal_to_noise_formulas():
    values = np.array([[10.0, 20.0]])
    assert signal_to_noise(values, "larger")[0] == pytest.approx(-10 * np.log10(0.00625))
    assert signal_to_noise(values, "smaller")[0] == pytest.approx(-10 * np.log10(250))
    assert signal_to_noise(values, "nominal")[0] == pytest.approx(-10 * np.log10(50))
    assert signal_to_noise(values, "nominal_mean")[0] == pytest.approx(10 * np.log10(225 / 50))
    with pytest.raises(ValueError, match="strictement positives"):
        signal_to_noise([[0.0, 1.0]], "larger")


def test_response_table_ranks_the_strongest_factor_first():
    data = pd.concat([two_level(2)[1]] * 2, ignore_index=True)
    data["Y"] = 20 + data["A"] + 4 * data["B"] + np.repeat([0.1, -0.1], 4)
    summary = summarize_replicates(data, ["A", "B"], "Y", "larger")
    assert len(summary) == 4
    table = response_table(summary, ["A", "B"], "Moyenne").set_index("Facteur")
    assert table.loc["B", "Rang"] == 1
    assert table.loc["B", "Delta"] == pytest.approx(8)


def mixture_result():
    components = [FactorSpec(f"C{i}", low=0, high=1) for i in (1, 2, 3)]
    design = mixture_design(components, replicates=2, seed=2)
    data = design.coded_design
    noise = np.random.default_rng(4).normal(0, 0.05, len(data))
    data["Y"] = 5 * data["C1"] + 8 * data["C2"] + 6 * data["C3"] + 20 * data["C1"] * data["C2"] + noise
    names = ["C1", "C2", "C3"]
    metadata = {name: {"low": 0.0, "high": 1.0, "center": 0.5} for name in names}
    return fit_doe_model(
        data,
        response="Y",
        factors=names,
        config=AnalysisConfig(mixture_factors=names),
        model_units="coded",
        factor_metadata=metadata,
    )


def test_mixture_model_recovers_the_blend_and_tests_components_together():
    result = mixture_result()
    values = result.coefficients.set_index("Terme")["Coefficient"]
    assert values["C1:C2"] == pytest.approx(20, abs=0.5)
    assert result.coefficients["p"].iloc[:3].isna().all()
    linear = result.anova.iloc[0]
    assert (linear["Source"], linear["DDL"]) == ("Composants (linéaire)", 2)
    assert result.fit_statistics["R2"] > 0.99
    compute_diagnostics(result)


def test_mixture_optimum_is_a_real_blend():
    best = optimize_responses(
        {"Y": mixture_result()}, [ResponseGoal("Y", "maximize", 0, 20, 20)], samples=3000
    ).iloc[0]
    assert best[["C1", "C2", "C3"]].sum() == pytest.approx(1)
    # Maximum de 5a + 8b + 20ab avec a + b = 1.
    assert best["C1"] == pytest.approx(17 / 40, abs=0.02)


def test_optimizer_finds_an_interior_optimum_precisely():
    grid = np.array([(a, b) for a in (-1.0, 0, 1) for b in (-1.0, 0, 1)] * 2)
    data = pd.DataFrame(grid, columns=["A", "B"])
    data["Y"] = 9 - (data["A"] - 0.37) ** 2 - 2 * (data["B"] + 0.21) ** 2
    metadata = {
        "A": {"low": 100.0, "high": 200.0, "center": 150.0},
        "B": {"low": 0.0, "high": 10.0, "center": 5.0},
    }
    result = fit_doe_model(
        data,
        response="Y",
        factors=["A", "B"],
        config=AnalysisConfig(include_quadratic=True),
        model_units="coded",
        factor_metadata=metadata,
    )
    best = optimize_responses(
        {"Y": result}, [ResponseGoal("Y", "maximize", 0, 10, 10)], samples=2000
    ).iloc[0]
    assert best["A"] == pytest.approx(168.5, abs=0.5)
    assert best["B"] == pytest.approx(3.95, abs=0.05)


def test_simulation_results_have_no_p_values():
    factors = [FactorSpec(name, low=-1, high=1) for name in NAMES]
    data = definitive_screening(factors, center_points=3).coded_design
    data["Y"] = np.exp(1 + 0.4 * data["A"] + 0.2 * data["B"] + 0.1 * data["C"] ** 2)
    result = fit(data, NAMES, terms=[("A",), ("B",), ("C",), ("D",), ("A", "A")], deterministic=True)
    assert result.coefficients["p"].isna().all()
    assert not result.coefficients["Significatif"].any()
    assert result.lack_of_fit["p"].isna().all()
    assert np.isnan(result.predict(data.iloc[:1])["obs_ci_lower"][0])
    assert np.isfinite(result.fit_statistics["Erreur_prevision"])
    pareto_standardized_effects(result)

    data["Y"] = 4 + 2 * data["A"] + 1.0 * data["B"] ** 2
    ignored = fit(data, NAMES, terms=[("A",), ("D",), ("B", "B")], deterministic=True)
    assert any("« D » n'a aucun effet" in text for text in ignored.warnings)


def test_identical_repeats_do_not_fake_a_lack_of_fit():
    data = pd.DataFrame({"A": [-1.0, -0.5, 0, 0, 0, 0.5, 1]})
    data["Y"] = data["A"] ** 3 + data["A"]
    table = fit(data, ["A"]).lack_of_fit
    assert "Manque d'ajustement" not in set(table["Source"])


def test_verification_points_give_the_relative_error():
    data = pd.concat([two_level(2)[1]] * 2, ignore_index=True)
    data["Y"] = 10 + 2 * data["A"]
    result = fit(data, ["A", "B"])
    table = verification_errors(result, pd.DataFrame({"A": [0.5], "B": [0.0], "Y": [10.0]}))
    assert table["Ecart_pourcent"][0] == pytest.approx(10)


def test_small_saturating_design_warns_about_prediction():
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(size=(9, 3)), columns=["A", "B", "C"])
    data["Y"] = rng.normal(size=9)
    result = fit(data, ["A", "B", "C"])
    assert result.fit_statistics["R2_predit"] < 0
    diagnostic = compute_diagnostics(result)
    assert diagnostic.status == "Modèle à améliorer"
    assert any("moins bien" in text for text in diagnostic.messages)
    influence_plot(result, diagnostic)
