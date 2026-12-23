from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np
import pandas as pd

from .modeling import DOEModelResult

GoalType = Literal["minimize", "maximize", "target", "range"]


@dataclass(slots=True)
class ResponseGoal:
    """Ce qu'on attend d'une réponse.

    ``range`` est une exigence à respecter, sans chercher mieux : ``lower`` et ``upper`` peuvent être
    infinis. ``cautious`` demande alors que la marge d'erreur de la prévision tienne aussi dans les limites.
    """

    response: str
    goal: GoalType
    lower: float
    target: float
    upper: float
    weight: float = 1.0
    importance: float = 1.0
    cautious: bool = False

    @property
    def marks(self) -> list[float]:
        """Valeurs à tracer sur un graphique."""
        values = [self.lower, self.upper] if self.goal == "range" else [self.target]
        return [float(value) for value in values if np.isfinite(value)]

    def text(self, write: Callable[[float], str]) -> str:
        """La valeur visée ou la limite, en mots."""
        if self.goal != "range":
            return write(self.target)
        if len(self.marks) == 2:
            return f"{write(self.lower)} à {write(self.upper)}"
        return f"au plus {write(self.upper)}" if np.isfinite(self.upper) else f"au moins {write(self.lower)}"


def individual_desirability(values: np.ndarray, goal: ResponseGoal) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    desirability = np.zeros_like(values, dtype=float)
    weight = max(float(goal.weight), 1e-9)

    if goal.goal == "maximize":
        desirability = np.where(
            values <= goal.lower,
            0.0,
            np.where(
                values >= goal.target,
                1.0,
                ((values - goal.lower) / max(goal.target - goal.lower, 1e-12)) ** weight,
            ),
        )
    elif goal.goal == "minimize":
        desirability = np.where(
            values >= goal.upper,
            0.0,
            np.where(
                values <= goal.target,
                1.0,
                ((goal.upper - values) / max(goal.upper - goal.target, 1e-12)) ** weight,
            ),
        )
    elif goal.goal == "target":
        left = np.where(
            values <= goal.lower,
            0.0,
            ((values - goal.lower) / max(goal.target - goal.lower, 1e-12)) ** weight,
        )
        right = np.where(
            values >= goal.upper,
            0.0,
            ((goal.upper - values) / max(goal.upper - goal.target, 1e-12)) ** weight,
        )
        desirability = np.where(values <= goal.target, left, right)
        desirability = np.where(np.isclose(values, goal.target), 1.0, desirability)
    elif goal.goal == "range":
        desirability = ((values >= goal.lower) & (values <= goal.upper)).astype(float)
    else:
        raise ValueError(f"Objectif inconnu : {goal.goal}")

    return np.clip(desirability, 0.0, 1.0)


def _categorical_combinations(result: DOEModelResult) -> list[tuple]:
    levels = []
    for factor in result.categorical_factors:
        known = list(result.factor_metadata.get(factor, {}).get("levels") or [])
        levels.append(known or result.clean_original[factor].dropna().unique().tolist())
    return list(product(*levels))


def _shared_domain(models: dict[str, DOEModelResult]) -> tuple[np.ndarray, np.ndarray]:
    first = next(iter(models.values()))
    bounds = [first.physical_domain(factor) for factor in first.quantitative_factors]
    return (
        np.array([float(low) for low, _ in bounds]),
        np.array([float(high) for _, high in bounds]),
    )


def _respect_domain(
    values: np.ndarray, low: np.ndarray, high: np.ndarray, mixture: np.ndarray, integer: np.ndarray
) -> np.ndarray:
    """Ramène des réglages dans leurs limites, et la somme des proportions à 1."""
    values = np.clip(values, low, high)
    if mixture.any():
        for _ in range(100):
            gap = 1 - values[:, mixture].sum(axis=1, keepdims=True)
            if np.all(np.abs(gap) < 1e-12):
                break
            # On répartit l'écart selon la place qu'il reste à chaque composant.
            parts = values[:, mixture]
            room = np.where(gap > 0, high[mixture] - parts, parts - low[mixture])
            total = np.maximum(room.sum(axis=1, keepdims=True), 1e-300)
            values[:, mixture] = np.clip(parts + gap * room / total, low[mixture], high[mixture])
    values[:, integer] = np.round(values[:, integer])
    return values


def _candidate_space(
    models: dict[str, DOEModelResult],
    *,
    samples: int,
    seed: int,
) -> pd.DataFrame:
    first = next(iter(models.values()))
    rng = np.random.default_rng(seed)
    quantitative = first.quantitative_factors
    low, high = _shared_domain(models)
    mixture, integer = _factor_masks(first)
    combinations = _categorical_combinations(first)
    per_combination = max(50, int(np.ceil(samples / len(combinations))))

    # Les sommets et le centre s'ajoutent au tirage : un optimum est souvent sur une frontière.
    fixed = [first.model_to_physical(pd.DataFrame(0.0, index=[0], columns=quantitative)).to_numpy()]
    if mixture.any():
        fixed = [((low + high) / 2)[None, :]]
    if 0 < len(quantitative) <= 12:
        fixed.append(np.array(list(product(*zip(low, high)))))

    frames: list[pd.DataFrame] = []
    for combination in combinations:
        random = rng.uniform(low, high, size=(per_combination, len(quantitative)))
        if mixture.any():
            # Un tirage de Dirichlet couvre régulièrement tous les mélanges possibles.
            shares = rng.dirichlet(np.ones(int(mixture.sum())), size=per_combination)
            random[:, mixture] = low[mixture] + shares * (1 - low[mixture].sum())
        values = _respect_domain(np.vstack([*fixed, random]), low, high, mixture, integer)
        frame = pd.DataFrame(values, columns=quantitative)
        for factor, level in zip(first.categorical_factors, combination):
            frame[factor] = level
        frames.append(frame[first.factors])
    return pd.concat(frames, ignore_index=True).drop_duplicates(ignore_index=True)


def _factor_masks(result: DOEModelResult) -> tuple[np.ndarray, np.ndarray]:
    names = result.quantitative_factors
    return (
        np.array([name in result.config.mixture_factors for name in names], dtype=bool),
        np.array(
            [result.factor_metadata.get(name, {}).get("kind") == "integer" for name in names],
            dtype=bool,
        ),
    )


def _excess(low: np.ndarray, high: np.ndarray, goal: ResponseGoal) -> np.ndarray:
    """De combien une prévision sort des limites, dans l'unité de la réponse."""
    below = goal.lower - low if goal.goal != "minimize" else np.zeros(len(low))
    above = high - goal.upper if goal.goal != "maximize" else np.zeros(len(high))
    return np.nan_to_num(np.maximum(0.0, np.maximum(below, above)), nan=np.inf)


def _score(
    candidates: pd.DataFrame, models: dict[str, DOEModelResult], goals: list[ResponseGoal]
) -> pd.DataFrame:
    """Ajoute à chaque réglage ses prévisions, sa désirabilité et ce qui dépasse des limites."""
    scored = candidates.copy()
    excess = np.zeros(len(scored))
    room = np.full(len(scored), np.inf)
    gain = np.zeros(len(scored))
    weighted_log = np.zeros(len(scored))
    total_importance = 0.0
    for goal in goals:
        model = models[goal.response]
        table = model.predict_physical(candidates)
        mean = table["mean"].to_numpy(dtype=float)
        desirability = np.nan_to_num(individual_desirability(mean, goal))
        spread = float(np.ptp(model.clean_original[goal.response].to_numpy(dtype=float))) or 1.0
        low = high = mean
        if goal.goal == "range":
            if goal.cautious:
                low, high = prediction_bounds(model, table)
            room = np.minimum(room, np.minimum(low - goal.lower, goal.upper - high) / spread)
        elif goal.goal != "target":
            gain += (mean if goal.goal == "maximize" else -mean) / spread
        excess += (_excess(low, high, goal) / spread) ** 2
        scored[f"Prediction_{goal.response}"] = mean
        scored[f"Desirabilite_{goal.response}"] = desirability
        importance = max(float(goal.importance), 1e-9)
        weighted_log += importance * np.log(np.clip(desirability, 1e-12, 1.0))
        total_importance += importance
    scored["Desirabilite_globale"] = np.exp(weighted_log / total_importance)
    scored["Depassement"] = np.sqrt(excess)
    scored["Gain"] = gain
    scored["Marge"] = np.where(np.isfinite(room), room, 0.0)
    return scored


def prediction_bounds(model: DOEModelResult, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Marge d'erreur d'un nouvel essai ou d'un nouveau calcul, réduite à la prévision si elle est inconnue."""
    mean = table["mean"].to_numpy(dtype=float)
    if model.config.deterministic:
        low, high = model.likely_range(mean)
    else:
        low, high = table["obs_ci_lower"].to_numpy(dtype=float), table["obs_ci_upper"].to_numpy(dtype=float)
    return np.where(np.isfinite(low), low, mean), np.where(np.isfinite(high), high, mean)


def _best_first(scored: pd.DataFrame) -> pd.DataFrame:
    """D'abord les limites, puis les objectifs, puis la distance aux limites.

    Au-delà des cibles, la désirabilité ne bouge plus : la valeur prévue départage alors les réglages.
    """
    return scored.sort_values(
        ["Depassement", "Desirabilite_globale", "Gain", "Marge"],
        ascending=[True, False, False, False],
        kind="stable",
    )


def score_settings(
    models: dict[str, DOEModelResult], goals: list[ResponseGoal], settings: pd.DataFrame
) -> pd.DataFrame:
    """Note des réglages choisis, du meilleur au moins bon."""
    return _best_first(_score(settings, models, goals)).reset_index(drop=True)


def _refine(
    scored: pd.DataFrame,
    models: dict[str, DOEModelResult],
    goals: list[ResponseGoal],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Cherche de plus en plus près autour des meilleurs réglages déjà trouvés."""
    first = next(iter(models.values()))
    names = first.quantitative_factors
    if not names:
        return scored
    low, high = _shared_domain(models)
    mixture, integer = _factor_masks(first)
    for width in (0.1, 0.03, 0.01, 0.003, 0.001):
        starts = _best_first(scored).head(5)
        nearby = starts.loc[starts.index.repeat(200), first.factors].reset_index(drop=True)
        values = nearby[names].to_numpy(dtype=float)
        # Un facteur sur deux reste en place, ce qui permet de longer une frontière.
        moves = rng.normal(0, width, values.shape) * (high - low) * rng.integers(0, 2, values.shape)
        nearby[names] = _respect_domain(values + moves, low, high, mixture, integer)
        scored = pd.concat([scored, _score(nearby, models, goals)], ignore_index=True)
    return scored


def optimize_responses(
    models: dict[str, DOEModelResult],
    goals: list[ResponseGoal],
    *,
    samples: int = 20000,
    seed: int = 2026,
    top_n: int = 20,
) -> pd.DataFrame:
    if not goals:
        raise ValueError("Définissez au moins un objectif de réponse.")
    missing_models = [goal.response for goal in goals if goal.response not in models]
    if missing_models:
        raise ValueError(f"Modèles manquants : {', '.join(missing_models)}")

    candidates = _candidate_space(models, samples=samples, seed=seed)
    scored = _refine(
        _score(candidates, models, goals), models, goals, np.random.default_rng(seed + 1)
    )
    factors = next(iter(models.values())).factors
    best = (
        _best_first(scored)
        .drop_duplicates(factors)
        .head(top_n)
        .reset_index(drop=True)
    )

    # Intervalles des meilleures solutions seulement, pour garder une exécution rapide.
    for goal in goals:
        prediction = models[goal.response].predict_physical(best[models[goal.response].factors])
        best[f"IC_bas_{goal.response}"] = prediction["mean_ci_lower"].to_numpy()
        best[f"IC_haut_{goal.response}"] = prediction["mean_ci_upper"].to_numpy()
        best[f"IP_bas_{goal.response}"] = prediction["obs_ci_lower"].to_numpy()
        best[f"IP_haut_{goal.response}"] = prediction["obs_ci_upper"].to_numpy()
    return best
