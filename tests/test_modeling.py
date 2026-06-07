import numpy as np
import pandas as pd

from doe.diagnostics import compute_diagnostics
from doe.modeling import AnalysisConfig, fit_doe_model


def synthetic_factorial_data(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for replicate in range(3):
        for a in (-1, 1):
            for b in (-1, 1):
                for c in (-1, 1):
                    y = 10 + 3 * a - 2 * b + 1.5 * a * b + rng.normal(0, 0.15)
                    rows.append({"A": a, "B": b, "C": c, "Y": y})
    return pd.DataFrame(rows)


def test_fit_recovers_significant_terms_and_predictive_r2():
    data = synthetic_factorial_data()
    result = fit_doe_model(
        data,
        response="Y",
        factors=["A", "B", "C"],
        config=AnalysisConfig(include_interactions=True, include_quadratic=False),
    )
    significant = set(
        result.coefficients.loc[
            (result.coefficients["p"] < 0.05) & (result.coefficients["Terme"] != "Intercept"),
            "Terme",
        ]
    )
    assert "A" in significant
    assert "B" in significant
    assert "A:B" in significant
    assert result.fit_statistics["R2_predit"] > 0.9
    assert result.fit_statistics["DDL_residuels"] > 0


def test_lack_of_fit_separates_pure_error():
    data = synthetic_factorial_data()
    result = fit_doe_model(
        data,
        response="Y",
        factors=["A", "B", "C"],
        config=AnalysisConfig(include_interactions=True),
    )
    sources = set(result.lack_of_fit["Source"])
    assert "Erreur pure" in sources
    assert "Manque d'ajustement" in sources
    pure_error_df = result.lack_of_fit.loc[
        result.lack_of_fit["Source"] == "Erreur pure", "DDL"
    ].iloc[0]
    assert pure_error_df == 16


def test_diagnostics_contains_influence_and_tests():
    data = synthetic_factorial_data()
    result = fit_doe_model(
        data,
        response="Y",
        factors=["A", "B", "C"],
        config=AnalysisConfig(include_interactions=True),
    )
    diagnostics = compute_diagnostics(result)
    assert not diagnostics.tests.empty
    assert len(diagnostics.influence) == len(data)
    assert {"Residu_studentise", "Levier", "Cook_D", "DFFITS"}.issubset(
        diagnostics.influence.columns
    )


def test_prediction_returns_mean_and_intervals():
    data = synthetic_factorial_data()
    result = fit_doe_model(
        data,
        response="Y",
        factors=["A", "B", "C"],
        config=AnalysisConfig(include_interactions=True),
    )
    prediction = result.predict(pd.DataFrame([{"A": 1, "B": -1, "C": 0}]))
    expected_columns = {"mean", "mean_ci_lower", "mean_ci_upper", "obs_ci_lower", "obs_ci_upper"}
    assert expected_columns.issubset(prediction.columns)
