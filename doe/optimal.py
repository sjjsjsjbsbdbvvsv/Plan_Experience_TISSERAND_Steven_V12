"""Plans D-optimaux : le meilleur choix d'essais quand un plan classique est impossible."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from math import prod

import numpy as np
import pandas as pd
from patsy import dmatrix

from .designs import (
    DesignResult,
    FactorSpec,
    _factor_columns,
    _randomize_and_annotate,
    code_physical,
)
from .modeling import (
    AnalysisConfig,
    Term,
    _normalize_terms,
    _standard_terms,
    _term_formula,
)

_MAX_CANDIDATES = 20_000


@dataclass(slots=True)
class LinearConstraint:
    """Limite sur une combinaison de réglages, par exemple 2 × pression + vitesse <= 300."""

    coefficients: dict[str, float]
    lower: float = -np.inf
    upper: float = np.inf

    def allows(self, settings: pd.DataFrame) -> np.ndarray:
        total = sum(
            coefficient * settings[name].astype(float)
            for name, coefficient in self.coefficients.items()
        )
        return ((total >= self.lower - 1e-9) & (total <= self.upper + 1e-9)).to_numpy()


@dataclass(slots=True)
class OptimalSelection:
    indices: np.ndarray
    log_determinant: float
    efficiency: float
    candidates: int = field(default=0)


def select_d_optimal(
    matrix: np.ndarray, runs: int, *, seed: int = 2026, restarts: int = 10, repeats: bool = True
) -> OptimalSelection:
    """Choisit ``runs`` lignes de ``matrix`` qui rendent les coefficients les plus précis.

    Sans ``repeats``, une ligne n'est prise qu'une fois.
    """
    count, columns = matrix.shape
    if runs < columns:
        raise ValueError(f"Ce modèle demande au moins {columns} essais.")
    if not repeats and runs > count:
        raise ValueError(f"Il n'existe que {count} essais différents.")
    if np.linalg.matrix_rank(matrix) < columns:
        raise ValueError("Les réglages autorisés ne permettent pas d'estimer tous les termes du modèle.")
    # Une base orthonormée des candidats évite les problèmes d'échelle sans changer le choix.
    basis, triangle = np.linalg.qr(matrix)
    rng = np.random.default_rng(seed)
    best: np.ndarray | None = None
    best_value = -np.inf
    for _ in range(restarts):
        chosen = _starting_rows(basis, runs, rng, repeats)
        inverse = np.linalg.inv(basis[chosen].T @ basis[chosen])
        for _ in range(50):
            improved = False
            for position in range(runs):
                variance = np.einsum("ij,jk,ik->i", basis, inverse, basis)
                old = basis[chosen[position]]
                covariance = basis @ (inverse @ old)
                old_variance = variance[chosen[position]]
                # Gain du déterminant quand la ligne en place est échangée contre chaque candidat.
                gain = variance - old_variance - variance * old_variance + covariance**2
                if not repeats:
                    gain[chosen] = -np.inf
                candidate = int(np.argmax(gain))
                if gain[candidate] > 1e-8:
                    chosen[position] = candidate
                    inverse = np.linalg.inv(basis[chosen].T @ basis[chosen])
                    improved = True
            if not improved:
                break
        value = np.linalg.slogdet(basis[chosen].T @ basis[chosen])[1]
        if value > best_value + 1e-9:
            best, best_value = chosen.copy(), value
    assert best is not None
    log_determinant = best_value + 2 * float(np.log(np.abs(np.diag(triangle))).sum())
    return OptimalSelection(
        np.sort(best), log_determinant, float(np.exp(log_determinant / columns) / runs), count
    )


def _starting_rows(basis: np.ndarray, runs: int, rng: np.random.Generator, repeats: bool) -> np.ndarray:
    """Départ au hasard, complété par les candidats les moins bien couverts."""
    columns = basis.shape[1]
    first = rng.choice(len(basis), size=max(1, columns // 2), replace=False)
    chosen = list(first)
    information = basis[first].T @ basis[first] + 1e-6 * np.eye(columns)
    while len(chosen) < runs:
        inverse = np.linalg.inv(information)
        variance = np.einsum("ij,jk,ik->i", basis, inverse, basis)
        score = variance * rng.uniform(0.8, 1.0, len(basis))
        if not repeats:
            score[chosen] = -np.inf
        row = int(np.argmax(score))
        chosen.append(row)
        information += np.outer(basis[row], basis[row])
    return np.array(chosen)


def _alone(chosen: np.ndarray) -> int:
    """Nombre d'essais que les autres ne permettent pas de prévoir (levier de 1)."""
    leverage = np.einsum("ij,ji->i", chosen, np.linalg.pinv(chosen))
    return int(np.sum(leverage > 1.0 - 1e-8))


def _candidate_settings(factors: list[FactorSpec], levels: int, seed: int) -> pd.DataFrame:
    choices = []
    for factor in factors:
        if factor.kind == "categorical":
            choices.append(factor.physical_levels())
            continue
        values = np.linspace(float(factor.low), float(factor.high), levels)
        choices.append(list(np.unique(np.round(values).astype(int) if factor.kind == "integer" else values)))
    names = [factor.name for factor in factors]
    if prod(len(values) for values in choices) <= _MAX_CANDIDATES:
        return pd.DataFrame(list(product(*choices)), columns=names)
    rng = np.random.default_rng(seed)
    sample = {
        name: [values[index] for index in rng.integers(len(values), size=_MAX_CANDIDATES)]
        for name, values in zip(names, choices)
    }
    return pd.DataFrame(sample).drop_duplicates(ignore_index=True)


def d_optimal_design(
    factors: list[FactorSpec],
    runs: int,
    *,
    config: AnalysisConfig | None = None,
    constraints: list[LinearConstraint] | None = None,
    forbidden: list[dict[str, object]] | None = None,
    levels: int | None = None,
    repeats: bool = True,
    checkable: bool = False,
    randomize: bool = True,
    seed: int = 2026,
) -> DesignResult:
    """Plan D-optimal pour le modèle décrit par ``config``.

    ``forbidden`` liste les combinaisons impossibles, par exemple ``{"Matière": "PA66",
    "Température": 60}``. ``constraints`` limite des combinaisons de réglages.
    Sans ``repeats``, chaque essai est différent : une simulation relancée n'apprend rien. Le plan peut
    alors compter moins de ``runs`` essais, s'il n'existe pas assez de combinaisons.
    Avec ``checkable``, des essais s'ajoutent jusqu'à ce que chacun puisse être prévu par les autres. Un
    essai seul à porter un terme passe exactement par le modèle, et l'erreur n'est plus mesurable.
    """
    names = _factor_columns(factors)
    config = config or AnalysisConfig()
    categorical = {factor.name for factor in factors if factor.kind == "categorical"}
    terms: list[Term] = _normalize_terms(
        config.terms
        if config.terms is not None
        else _standard_terms(names, set(names) - categorical, config),
        names,
        categorical,
    )
    highest = max((term.count(name) for term in terms for name in term), default=1)
    if levels is None:
        # Une limite coupe le domaine entre deux niveaux : une grille plus fine s'en approche mieux.
        # Sans répétition, elle offre assez d'essais différents.
        levels = max(5, highest + 1) if constraints or forbidden or not repeats else highest + 1
    settings = _candidate_settings(factors, levels, seed)
    allowed = np.ones(len(settings), dtype=bool)
    for constraint in constraints or []:
        allowed &= constraint.allows(settings)
    for combination in forbidden or []:
        unknown = set(combination) - set(names)
        if unknown or not combination:
            raise ValueError(f"Combinaison interdite incorrecte : {', '.join(unknown) or 'vide'}")
        match = np.ones(len(settings), dtype=bool)
        for name, value in combination.items():
            match &= (
                (settings[name] == value).to_numpy()
                if name in categorical
                else np.isclose(settings[name].astype(float), float(value))
            )
        allowed &= ~match
    settings = settings[allowed].reset_index(drop=True)
    if settings.empty:
        raise ValueError("Aucun réglage ne respecte toutes les limites.")

    internal = {name: f"X{index}" for index, name in enumerate(names)}
    coded = code_physical(settings, factors)
    formula = " + ".join(["1", *(_term_formula(term, internal, categorical) for term in terms)])
    matrix = np.asarray(dmatrix(formula, coded.rename(columns=internal)), dtype=float)
    if not repeats:
        runs = min(runs, len(settings))
    selection = select_d_optimal(matrix, runs, seed=seed, repeats=repeats)
    if checkable:
        largest = 2 * matrix.shape[1] if repeats else min(2 * matrix.shape[1], len(settings))
        larger, size = selection, runs
        while (alone := _alone(matrix[larger.indices])) and size < largest:
            # Un essai ajouté accompagne au plus un essai isolé : on avance prudemment, par moitié.
            size = min(largest, size + max(1, alone // 2))
            larger = select_d_optimal(matrix, size, seed=seed, restarts=2, repeats=repeats)
        if not alone and size > runs:
            # Le nombre d'essais est trouvé : la recherche complète donne le meilleur plan de cette taille.
            best = select_d_optimal(matrix, size, seed=seed, repeats=repeats)
            selection, runs = larger if _alone(matrix[best.indices]) else best, size
    physical, chosen = _randomize_and_annotate(
        settings.iloc[selection.indices].reset_index(drop=True),
        coded.iloc[selection.indices].reset_index(drop=True),
        randomize=randomize,
        seed=seed,
    )
    return DesignResult(
        physical,
        chosen,
        {
            "name": f"Plan D-optimal, {runs} essais",
            "plan_type": "d_optimal",
            "runs": runs,
            "terms": terms,
            "d_efficiency": selection.efficiency,
            "candidates": selection.candidates,
            "center_points": 0,
            "randomized": randomize,
            "seed": seed,
            "blocks": 1,
        },
    )
