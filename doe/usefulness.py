"""Un effet démontré est-il assez grand pour compter ? Taille de chaque effet et son incertitude."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
import pandas as pd
from scipy import stats

from .modeling import DOEModelResult, Term

USEFUL = "Utile"
LIKELY_USEFUL = "Sans doute utile"
LIKELY_SMALL = "Sans doute trop faible"
TOO_SMALL = "Trop faible pour compter"
EXCLUDED = "Aucun effet utile"
OPEN = "Impossible à exclure"


@dataclass(slots=True)
class EffectSize:
    """Plus grand changement de la réponse obtenu en déplaçant un seul réglage dans sa plage.

    ``low`` et ``high`` l'encadrent. Ils valent NaN quand les essais ne mesurent aucune erreur.
    """

    factor: str
    size: float
    low: float
    high: float
    demonstrated: bool
    verdict: str = ""


def middle_settings(result: DOEModelResult, factor: str) -> list[dict[str, object]]:
    """Les autres réglages au milieu de leur plage, avec chaque niveau des autres choix."""
    fixed: dict[str, object] = {}
    choices: dict[str, list[object]] = {}
    for name in result.factors:
        if name == factor:
            continue
        if name in result.categorical_factors:
            choices[name] = sorted(result.clean_original[name].unique().tolist(), key=str)
        else:
            low, high = result.physical_domain(name)
            fixed[name] = (float(low) + float(high)) / 2
    return [{**fixed, **dict(zip(choices, levels))} for levels in product(*choices.values())]


def _levels(result: DOEModelResult, factor: str) -> list[object]:
    if factor in result.categorical_factors:
        return sorted(result.clean_original[factor].unique().tolist(), key=str)
    low, high = map(float, result.physical_domain(factor))
    # Une courbe peut culminer à l'intérieur de la plage.
    return np.linspace(low, high, 5 if (factor, factor) in result.terms else 2).tolist()


def _contexts(result: DOEModelResult, factor: str, visible: set[Term]) -> list[list[dict[str, object]]]:
    """Situations où juger le réglage : aux extrêmes de ceux avec qui il interagit."""
    partners = [
        name
        for name in result.factors
        if name != factor and any({name, factor} == set(term) for term in visible)
    ]
    middle = middle_settings(result, factor)
    ends = [
        _levels(result, name)
        if name in result.categorical_factors
        else [float(value) for value in result.physical_domain(name)]
        for name in partners
    ]
    return [[{**row, **dict(zip(partners, levels))} for row in middle] for levels in product(*ends)]


def _margins(result: DOEModelResult, contrasts: np.ndarray, alpha: float) -> np.ndarray:
    """Demi-largeur de l'intervalle de confiance de chaque écart entre deux prévisions."""
    if result.config.deterministic:
        # Un calcul n'a pas de hasard : seule compte l'erreur du modèle.
        return np.full(len(contrasts), 2 * result.fit_statistics["Erreur_prevision"])
    if result.lenth is not None:
        spread = result.lenth.pseudo_error / 2 * np.linalg.norm(contrasts, axis=1)
        return stats.t.ppf(1 - alpha / 2, result.lenth.degrees_of_freedom) * spread
    variance, degrees = result.mean_variance(contrasts)
    return stats.t.ppf(1 - alpha / 2, degrees) * np.sqrt(variance)


def effect_size(result: DOEModelResult, factor: str, visible: set[Term]) -> EffectSize:
    """Taille d'un effet, dans l'unité de la réponse."""
    demonstrated = any(factor in term for term in visible)
    if not any(factor in term for term in result.terms):
        return EffectSize(factor, np.nan, np.nan, np.nan, demonstrated)
    levels = _levels(result, factor)
    best, low, high = 0.0, 0.0, 0.0
    for rows in _contexts(result, factor, visible):
        frame = pd.DataFrame([{**row, factor: level} for level in levels for row in rows])
        shape = (len(levels), len(rows), -1)
        if result.has_curved_scale:
            means = result.predict_physical(frame)["mean"].to_numpy().reshape(shape).mean(axis=1)[:, 0]
            gaps = np.array([abs(means[b] - means[a]) for a, b in combinations(range(len(levels)), 2)])
            error = result.fit_statistics["Erreur_prevision"] if result.config.deterministic else np.nan
            margins = np.full(len(gaps), 2 * error)
        else:
            matrix = result.physical_matrix(frame).reshape(shape).mean(axis=1)
            contrasts = np.array([matrix[b] - matrix[a] for a, b in combinations(range(len(levels)), 2)])
            gaps = np.abs(contrasts @ np.asarray(result.model.params, dtype=float))
            margins = _margins(result, contrasts, result.config.alpha)
        place = int(gaps.argmax())
        if gaps[place] >= best:
            best, low = float(gaps[place]), float(np.maximum(0.0, gaps[place] - margins[place]))
        high = float(np.maximum(high, (gaps + margins).max()))
    return EffectSize(factor, best, low, high, demonstrated)


def judge(size: EffectSize, threshold: float, *, can_exclude: bool = True) -> str:
    """Compare un effet à l'écart qui compte pour l'utilisateur, incertitude comprise."""
    if not size.demonstrated:
        return EXCLUDED if can_exclude and size.high < threshold else OPEN
    if size.low >= threshold:
        return USEFUL
    if size.high < threshold:
        return TOO_SMALL
    return LIKELY_USEFUL if size.size >= threshold else LIKELY_SMALL
