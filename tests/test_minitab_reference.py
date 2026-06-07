"""Cas de référence publié dans le guide Minitab Getting Started, chapitre DOE."""

import numpy as np
import pandas as pd

from doe.modeling import AnalysisConfig, fit_doe_model


def test_minitab_two_factor_three_replicate_reference():
    # Codage Minitab de l'exemple : système Nouveau=-1 / Actuel=+1,
    # emballage A=-1 / B=+1.
    data = pd.DataFrame(
        {
            "Système": [1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, -1],
            "Emballage": [-1, 1, 1, 1, -1, 1, -1, 1, -1, 1, -1, -1],
            "Heures": [14.72, 9.62, 13.81, 7.97, 12.52, 13.78, 14.64, 9.41, 13.89, 13.89, 12.57, 14.06],
        }
    )
    result = fit_doe_model(
        data,
        response="Heures",
        factors=["Système", "Emballage"],
        config=AnalysisConfig(include_interactions=True, alpha=0.05),
        model_units="coded",
    )
    coefficients = result.coefficients.set_index("Terme")["Coefficient"]
    assert np.isclose(coefficients["Intercept"], 12.5733333333, atol=5e-4)
    assert np.isclose(coefficients["Système"], 1.5483333333, atol=5e-4)
    assert np.isclose(coefficients["Emballage"], -1.16, atol=5e-4)
    assert np.isclose(coefficients["Système:Emballage"], 0.865, atol=5e-4)
    assert np.isclose(result.fit_statistics["R2"], 0.9379, atol=5e-4)
    assert np.isclose(result.fit_statistics["R2_ajuste"], 0.9146, atol=5e-4)
    assert np.isclose(result.fit_statistics["R2_predit"], 0.8602, atol=6e-4)
