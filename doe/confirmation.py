from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(slots=True)
class ConfirmationAssessment:
    n: int
    observed_mean: float
    predicted_mean: float
    absolute_error: float
    relative_error_percent: float
    inside_prediction_interval: bool | None
    status: str
    message: str


def assess_confirmation(
    values: Iterable[float],
    *,
    predicted_mean: float,
    prediction_low: float | None = None,
    prediction_high: float | None = None,
    practical_tolerance: float | None = None,
    deterministic: bool = False,
) -> ConfirmationAssessment:
    """Compare la moyenne des mesures à la prévision.

    L'intervalle doit être celui d'une moyenne d'autant d'essais :
    ``predict_physical(reglage, future_n=len(values))``.
    """
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        raise ValueError("Saisissez au moins une mesure de confirmation.")

    observed = float(np.mean(array))
    error = observed - float(predicted_mean)
    relative = abs(error) / max(abs(float(predicted_mean)), 1e-12) * 100

    inside: bool | None = None
    if prediction_low is not None and prediction_high is not None:
        if np.isfinite(prediction_low) and np.isfinite(prediction_high):
            inside = float(prediction_low) <= observed <= float(prediction_high)

    tolerance_ok: bool | None = None
    if practical_tolerance is not None and practical_tolerance >= 0:
        tolerance_ok = abs(error) <= practical_tolerance

    if inside is False or tolerance_ok is False:
        status = "À investiguer"
        message = (
            "Le résultat de confirmation s'écarte de la prévision. Vérifiez la stabilisation, la mesure, "
            "un facteur non maîtrisé ou un modèle insuffisant avant de standardiser."
        )
    elif inside is True or tolerance_ok is True:
        status = "Confirmé"
        message = "Le résultat de confirmation est compatible avec la prévision du modèle."
    else:
        status = "Informatif"
        message = "La moyenne mesurée est comparée à la prévision, mais aucun critère d'acceptation n'est disponible."

    if deterministic:
        if status == "À investiguer":
            message = (
                "Le calcul s'écarte de la prévision : le modèle est trop simple à cet endroit. Ajoutez des calculs "
                "autour de ce réglage, ou vérifiez le maillage et les réglages transmis."
            )
        elif status == "Confirmé":
            message = "Le calcul est compatible avec la prévision du modèle."
        else:
            message = "Le calcul est comparé à la prévision, mais l'erreur du modèle n'est pas connue."
    elif len(array) < 3:
        message += " Trois essais au moins rendent cette vérification plus sûre."

    return ConfirmationAssessment(
        n=len(array),
        observed_mean=observed,
        predicted_mean=float(predicted_mean),
        absolute_error=float(error),
        relative_error_percent=float(relative),
        inside_prediction_interval=inside,
        status=status,
        message=message,
    )
