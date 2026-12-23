"""Points centraux arrondis, sur l'étude de la catapulte du NIST/SEMATECH e-Handbook, section 5.4.7.2."""

import pandas as pd
import pytest

from doe.modeling import CURVATURE_LABEL, AnalysisConfig, fit_doe_model

FACTORS = ["Hauteur", "Depart", "Elastiques", "Longueur", "Arret"]
# Au centre, l'arrêt vaut 62 au lieu de 62,5 et il y a 1 ou 2 élastiques.
CATAPULT = [
    (3.25, 0, 1, 0, 80, 28),
    (4, 10, 2, 2, 62, 99),
    (4.75, 20, 2, 4, 80, 126.5),
    (4.75, 0, 2, 4, 45, 126.5),
    (3.25, 20, 2, 4, 45, 45),
    (4.75, 0, 1, 0, 45, 35),
    (4, 10, 1, 2, 62, 45),
    (4.75, 20, 1, 0, 80, 28.25),
    (4.75, 0, 1, 4, 80, 85),
    (3.25, 20, 1, 0, 45, 8),
    (4.75, 20, 1, 4, 45, 36.5),
    (3.25, 0, 1, 4, 45, 33),
    (4, 10, 2, 2, 62, 84.5),
    (4.75, 20, 2, 0, 45, 28.5),
    (3.25, 0, 2, 0, 45, 33.5),
    (3.25, 20, 2, 0, 80, 36),
    (4.75, 0, 2, 0, 80, 84),
    (3.25, 20, 1, 4, 80, 45),
    (4, 10, 1, 2, 62, 37.5),
    (3.25, 0, 2, 4, 80, 106),
]
TERMS = [
    *((name,) for name in FACTORS),
    ("Hauteur", "Elastiques"), ("Elastiques", "Longueur"), ("Hauteur", "Longueur"),
]  # fmt: skip


def _fit(data):
    coded = data.copy()
    for name in FACTORS:
        low, high = data[name].min(), data[name].max()
        coded[name] = (data[name] - (low + high) / 2) / ((high - low) / 2)
    return fit_doe_model(
        coded, response="Distance", factors=FACTORS, config=AnalysisConfig(terms=TERMS), model_units="coded"
    )


def test_rounded_center_is_still_a_center():
    result = _fit(pd.DataFrame(CATAPULT, columns=[*FACTORS, "Distance"]))
    # Valeurs obtenues avec Minitab 22 sur les mêmes mesures.
    assert result.fit_statistics["RMSE"] == pytest.approx(10.0343, abs=1e-4)
    assert result.fit_statistics["R2"] == pytest.approx(0.9585, abs=1e-4)
    assert result.curvature["n_center"] == 4
    assert result.curvature["p"] == pytest.approx(0.067, abs=1e-3)


def test_intermediate_levels_are_not_centers():
    data = pd.DataFrame(CATAPULT, columns=[*FACTORS, "Distance"])
    data.loc[data["Hauteur"] == 4, "Hauteur"] = 4.5
    result = _fit(data)
    assert CURVATURE_LABEL not in set(result.coefficients["Terme"])
    assert any("4 essais ne sont ni aux extrêmes" in text for text in result.warnings)
