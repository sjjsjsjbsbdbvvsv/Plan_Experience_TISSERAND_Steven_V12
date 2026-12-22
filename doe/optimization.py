from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np
import pandas as pd

from .modeling import DOEModelResult

GoalType = Literal["minimize", "maximize", "target"]


@dataclass(slots=True)
class ResponseGoal:
    response: str
    goal: GoalType
    lower: float
    target: float
    upper: float
    weight: float = 1.0
    importance: float = 1.0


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
    else:
        raise ValueError(f"Objectif inconnu : {goal.goal}")

    return np.clip(desirability, 0.0, 1.0)


def _candidate_space(
    models: dict[str, DOEModelResult],
    *,
    samples: int,
    seed: int,
) -> pd.DataFrame:
    first = next(iter(models.values()))
    rng = np.random.default_rng(seed)
    quantitative = first.quantitative_factors
    categorical = first.categorical_factors

    categorical_levels = []
    for factor in categorical:
        metadata = first.factor_metadata.get(factor, {})
        levels = list(metadata.get("levels") or [])
        if not levels:
            levels = first.clean_original[factor].dropna().unique().tolist()
        categorical_levels.append(levels)
    categorical_combinations = list(product(*categorical_levels)) if categorical_levels else [()]
    per_combination = max(50, int(np.ceil(samples / len(categorical_combinations))))

    frames: list[pd.DataFrame] = []
    for combination in categorical_combinations:
        frame = pd.DataFrame(index=range(per_combination))
        for factor in quantitative:
            minimum, maximum = first.physical_domain(factor)
            minimum = float(minimum)
            maximum = float(maximum)
            frame[factor] = rng.uniform(minimum, maximum, size=per_combination)
        for factor, level in zip(categorical, combination):
            frame[factor] = level
        frames.append(frame[first.factors])

    candidates = pd.concat(frames, ignore_index=True).iloc[:samples].reset_index(drop=True)

    # Ajoute explicitement les sommets et le centre. Cela évite qu'une recherche
    # aléatoire manque un optimum situé sur la frontière d'un modèle linéaire.
    if len(quantitative) <= 12:
        extremes = []
        for factor in quantitative:
            extremes.append(
                [
                    float(first.physical_domain(factor)[0]),
                    float(first.physical_domain(factor)[1]),
                ]
            )
        deterministic_rows = []
        for quantitative_values in product(*extremes) if extremes else [()]:
            for categorical_values in categorical_combinations:
                row = dict(zip(quantitative, quantitative_values))
                row.update(dict(zip(categorical, categorical_values)))
                deterministic_rows.append(row)
        center_row = {}
        for factor in quantitative:
            metadata = first.factor_metadata.get(factor, {})
            if metadata:
                center_row[factor] = float(metadata.get("center", sum(first.physical_domain(factor)) / 2))
            else:
                center_row[factor] = float(first.clean_original[factor].median())
        for combination in categorical_combinations:
            row = dict(center_row)
            row.update(dict(zip(categorical, combination)))
            deterministic_rows.append(row)
        deterministic = pd.DataFrame(deterministic_rows, columns=first.factors)
        candidates = pd.concat([deterministic, candidates], ignore_index=True).drop_duplicates()

    for factor in quantitative:
        if first.factor_metadata.get(factor, {}).get("kind") == "integer":
            candidates[factor] = candidates[factor].round()

    return candidates[first.factors].drop_duplicates().reset_index(drop=True)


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
    weighted_log = np.zeros(len(candidates), dtype=float)
    total_importance = 0.0

    for goal in goals:
        prediction = models[goal.response].predict_physical(candidates)
        mean = prediction["mean"].to_numpy(dtype=float)
        desirability = individual_desirability(mean, goal)
        candidates[f"Prediction_{goal.response}"] = mean
        candidates[f"Desirabilite_{goal.response}"] = desirability
        importance = max(float(goal.importance), 1e-9)
        weighted_log += importance * np.log(np.clip(desirability, 1e-12, 1.0))
        total_importance += importance

    candidates["Desirabilite_globale"] = np.exp(weighted_log / total_importance)
    best = candidates.sort_values("Desirabilite_globale", ascending=False).head(top_n).reset_index(drop=True)

    # Intervalles des meilleures solutions seulement, pour garder une exécution rapide.
    for goal in goals:
        prediction = models[goal.response].predict_physical(best[models[goal.response].factors])
        best[f"IC_bas_{goal.response}"] = prediction["mean_ci_lower"].to_numpy()
        best[f"IC_haut_{goal.response}"] = prediction["mean_ci_upper"].to_numpy()
        best[f"IP_bas_{goal.response}"] = prediction["obs_ci_lower"].to_numpy()
        best[f"IP_haut_{goal.response}"] = prediction["obs_ci_upper"].to_numpy()
    return best
