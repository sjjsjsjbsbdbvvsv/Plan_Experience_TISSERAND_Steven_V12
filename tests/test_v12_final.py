import numpy as np
import pandas as pd

from doe.confirmation import assess_confirmation
from doe.designs import FactorSpec
from doe.diagnostics import compute_diagnostics
from doe.guidance import recommend_plan
from doe.modeling import AnalysisConfig, fit_doe_model
from doe.optimization import ResponseGoal, optimize_responses
from doe.plots import observed_vs_predicted, pareto_standardized_effects, residuals_four_in_one


def four_factor_specs():
    return [
        FactorSpec("Température", low=200, high=240, center=220, unit="°C"),
        FactorSpec("Pression", low=300, high=500, center=400, unit="bar"),
        FactorSpec("Temps", low=3, high=7, center=5, unit="s"),
        FactorSpec("Vitesse", low=40, high=80, center=60, unit="mm/s"),
    ]


def test_guided_recommendation_for_four_two_level_factors():
    recommendation = recommend_plan(
        four_factor_specs(), objective="Comprendre les effets", maximum_runs=20
    )
    assert recommendation.plan_label == "Factoriel complet"
    assert recommendation.runs == 16


def test_saturated_model_masks_invalid_statistics():
    data = pd.DataFrame(
        {
            "A": [-1, 1, -1, 1],
            "B": [-1, -1, 1, 1],
            "Y": [10, 12, 13, 18],
        }
    )
    result = fit_doe_model(
        data,
        response="Y",
        factors=["A", "B"],
        config=AnalysisConfig(include_interactions=True),
        model_units="coded",
        factor_metadata={
            "A": {"low": 0, "center": 5, "high": 10, "kind": "quantitative"},
            "B": {"low": 100, "center": 150, "high": 200, "kind": "quantitative"},
        },
    )
    diagnostics = compute_diagnostics(result)
    assert np.isnan(result.fit_statistics["R2_predit"])
    assert result.coefficients["p"].isna().all()
    assert result.anova.empty
    assert diagnostics.available is False
    assert diagnostics.status == "Modèle saturé"


def test_physical_prediction_with_coded_model():
    rows = []
    for repeat in range(3):
        for a in (-1, 1):
            for b in (-1, 1):
                rows.append({"A": a, "B": b, "Y": 20 + 2 * a + 3 * b})
    result = fit_doe_model(
        pd.DataFrame(rows),
        response="Y",
        factors=["A", "B"],
        config=AnalysisConfig(include_interactions=False),
        model_units="coded",
        factor_metadata={
            "A": {"low": 30, "center": 40, "high": 50, "kind": "quantitative"},
            "B": {"low": 300, "center": 400, "high": 500, "kind": "quantitative"},
        },
    )
    prediction = result.predict_physical(pd.DataFrame([{"A": 50, "B": 500}]))
    assert np.isclose(prediction["mean"].iloc[0], 25)


def test_optimizer_returns_physical_settings_and_intervals():
    rows = []
    rng = np.random.default_rng(1)
    for repeat in range(3):
        for a in (-1, 1):
            for b in (-1, 1):
                rows.append({"A": a, "B": b, "Y": 20 + 2 * a + 3 * b + rng.normal(0, 0.05)})
    result = fit_doe_model(
        pd.DataFrame(rows),
        response="Y",
        factors=["A", "B"],
        config=AnalysisConfig(include_interactions=False),
        model_units="coded",
        factor_metadata={
            "A": {"low": 30, "center": 40, "high": 50, "kind": "quantitative"},
            "B": {"low": 300, "center": 400, "high": 500, "kind": "quantitative"},
        },
    )
    optimized = optimize_responses(
        {"Y": result},
        [ResponseGoal("Y", "maximize", lower=15, target=25, upper=25)],
        samples=1000,
        top_n=3,
    )
    assert optimized["A"].between(30, 50).all()
    assert optimized["B"].between(300, 500).all()
    assert {"IP_bas_Y", "IP_haut_Y", "IC_bas_Y", "IC_haut_Y"}.issubset(optimized.columns)
    assert optimized.iloc[0]["A"] == 50
    assert optimized.iloc[0]["B"] == 500


def test_confirmation_assessment():
    assessment = assess_confirmation(
        [19.98, 20.01, 20.02],
        predicted_mean=20.0,
        prediction_low=19.8,
        prediction_high=20.2,
        practical_tolerance=0.1,
    )
    assert assessment.status == "Confirmé"
    assert assessment.inside_prediction_interval is True


def test_final_plots_are_created():
    rows = []
    rng = np.random.default_rng(2)
    for repeat in range(3):
        for a in (-1, 1):
            for b in (-1, 1):
                rows.append({"A": a, "B": b, "Y": 10 + a + 2 * b + rng.normal(0, 0.1)})
    result = fit_doe_model(
        pd.DataFrame(rows),
        response="Y",
        factors=["A", "B"],
        config=AnalysisConfig(include_interactions=True),
    )
    diagnostics = compute_diagnostics(result)
    assert pareto_standardized_effects(result).layout.title.text.startswith("Diagramme de Pareto")
    assert observed_vs_predicted(result).layout.title.text.startswith("Valeurs observées")
    assert residuals_four_in_one(result, diagnostics).layout.title.text == "Graphiques des résidus"
