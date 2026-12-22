"""Puissance : combien d'essais faut-il pour voir un effet utile ?"""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats


def _power(effect: float, sigma: float, corner_runs: int, error_df: int, alpha: float) -> float:
    if error_df < 1:
        return float("nan")
    noncentrality = corner_runs * effect**2 / (4 * sigma**2)
    critical = stats.f.isf(alpha, 1, error_df)
    return float(stats.ncf.sf(critical, 1, error_df, noncentrality))


def _check(sigma: float, alpha: float) -> None:
    if sigma <= 0:
        raise ValueError("L'écart-type doit être strictement positif.")
    if not 0 < alpha < 1:
        raise ValueError("Le risque alpha doit être compris entre 0 et 1.")


def _error_df(base_runs: int, replicates: int, center_points: int, model_terms: int) -> int:
    # Les points centraux servent d'abord à estimer la courbure, qui coûte un degré de liberté.
    return base_runs * replicates + center_points - 1 - model_terms - (center_points > 0)


def two_level_power(
    effect: float,
    sigma: float,
    *,
    base_runs: int,
    replicates: int = 1,
    center_points: int = 0,
    model_terms: int,
    alpha: float = 0.05,
) -> float:
    """Chance de détecter ``effect``, l'écart de réponse entre le niveau bas et le niveau haut.

    ``model_terms`` compte les termes du modèle sans la constante. Le résultat vaut ``nan``
    quand aucun essai ne reste pour estimer l'erreur.
    """
    _check(sigma, alpha)
    degrees = _error_df(base_runs, replicates, center_points, model_terms)
    return _power(effect, sigma, base_runs * replicates, degrees, alpha)


def replicates_needed(
    effect: float,
    sigma: float,
    *,
    base_runs: int,
    model_terms: int,
    center_points: int = 0,
    power: float = 0.80,
    alpha: float = 0.05,
    maximum: int = 100,
) -> int | None:
    """Plus petit nombre de répétitions atteignant la puissance, ou ``None`` au-delà du maximum."""
    if effect == 0:
        raise ValueError("L'effet à détecter doit être différent de zéro.")
    for replicates in range(1, maximum + 1):
        reached = two_level_power(
            effect,
            sigma,
            base_runs=base_runs,
            replicates=replicates,
            center_points=center_points,
            model_terms=model_terms,
            alpha=alpha,
        )
        if np.isfinite(reached) and reached >= power:
            return replicates
    return None


def detectable_effect(
    sigma: float,
    *,
    base_runs: int,
    replicates: int = 1,
    center_points: int = 0,
    model_terms: int,
    power: float = 0.80,
    alpha: float = 0.05,
) -> float:
    """Plus petit effet que le plan a de bonnes chances de montrer."""
    _check(sigma, alpha)
    if not alpha < power < 1:
        raise ValueError("La puissance doit être comprise entre le risque alpha et 1.")
    degrees = _error_df(base_runs, replicates, center_points, model_terms)
    if degrees < 1:
        return float("nan")
    runs = base_runs * replicates

    def gap(ratio: float) -> float:
        return _power(ratio, 1.0, runs, degrees, alpha) - power

    upper = 1.0
    while gap(upper) < 0:
        upper *= 2
    return sigma * float(optimize.brentq(gap, 0.0, upper))
