"""Plans économiques : fractionnaires, Plackett-Burman, criblage définitif, et leurs confusions."""

from __future__ import annotations

from functools import cache
from itertools import combinations, product
from math import comb

import numpy as np
import pandas as pd

from .designs import (
    DesignResult,
    FactorSpec,
    _factor_columns,
    _randomize_and_annotate,
    _sylvester_hadamard,
    map_coded_to_physical,
)

LETTERS = "ABCDEFGHJKLMNOP"
_ROMAN = {3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII", 9: "IX", 10: "X"}

# Générateurs usuels des ouvrages de référence, par (nombre de facteurs, nombre d'essais).
_STANDARD_GENERATORS: dict[tuple[int, int], list[str]] = {
    (3, 4): ["AB"],
    (4, 8): ["ABC"],
    (5, 8): ["AB", "AC"],
    (6, 8): ["AB", "AC", "BC"],
    (7, 8): ["AB", "AC", "BC", "ABC"],
    (5, 16): ["ABCD"],
    (6, 16): ["ABC", "BCD"],
    (7, 16): ["ABC", "BCD", "ACD"],
    (8, 16): ["BCD", "ACD", "ABC", "ABD"],
    (6, 32): ["ABCDE"],
    (7, 32): ["ABCD", "ABDE"],
    (8, 32): ["ABC", "ABD", "BCDE"],
    (7, 64): ["ABCDEF"],
    (8, 64): ["ABCD", "ABEF"],
}


def _krawtchouk(length: int) -> np.ndarray:
    return np.array(
        [
            [
                sum((-1) ** s * comb(w, s) * comb(length - w, j - s) for s in range(j + 1))
                for w in range(length + 1)
            ]
            for j in range(length + 1)
        ],
        dtype=float,
    )


def word_length_pattern(columns: list[int], base: int) -> tuple[int, ...]:
    """Nombre de relations de définition de chaque longueur (3, 4, 5...).

    ``columns`` décrit chaque facteur par les facteurs de base qu'il combine (bits).
    """
    k = len(columns)
    runs = np.arange(2**base)
    weights = np.zeros(2**base, dtype=int)
    for column in columns:
        weights += np.array([int(run & column).bit_count() & 1 for run in runs])
    counts = np.bincount(weights, minlength=k + 1)
    return tuple(int(v) for v in np.rint(_krawtchouk(k) @ counts / 2**base)[3:])


@cache
def _search_generators(k: int, base: int) -> tuple[int, ...]:
    """Recherche par faisceau des générateurs de moindre aberration."""
    parity = np.array(
        [[(run & word).bit_count() & 1 for word in range(2**base)] for run in range(2**base)]
    )
    words = [word for word in range(1, 2**base) if word.bit_count() >= 2]
    # Des générateurs tous de longueur impaire garantissent au moins la résolution IV.
    odd = [word for word in words if word.bit_count() % 2]
    pools = [words, odd] if len(odd) >= k - base else [words]
    return min((_beam(k, base, parity, pool) for pool in pools), key=lambda item: item[0])[1]


def _beam(
    k: int, base: int, parity: np.ndarray, candidates: list[int]
) -> tuple[tuple[float, ...], tuple[int, ...]]:
    start = parity[:, [1 << i for i in range(base)]].sum(axis=1)
    beam: list[tuple[tuple[int, ...], np.ndarray]] = [((), start)]
    best: tuple[float, ...] = ()
    for step in range(base + 1, k + 1):
        transform = _krawtchouk(step)[3:]
        scored = []
        seen = set()
        for chosen, weights in beam:
            for word in candidates:
                if word in chosen:
                    continue
                key = tuple(sorted((*chosen, word)))
                if key in seen:
                    continue
                seen.add(key)
                total = weights + parity[:, word]
                pattern = np.rint(transform @ np.bincount(total, minlength=step + 1) / 2**base)
                scored.append((tuple(pattern.tolist()), -word.bit_count(), key, (*chosen, word), total))
        scored.sort(key=lambda item: item[:3])
        beam = [(item[3], item[4]) for item in scored[:60]]
        best = scored[0][0]
    return best, beam[0][0]


def fractional_generators(k: int, runs: int) -> list[str]:
    """Générateurs du plan 2^(k-p), écrits avec les lettres des facteurs de base."""
    base = int(np.log2(runs)) if runs > 0 else 0
    if runs < 4 or 2**base != runs:
        raise ValueError("Le nombre d'essais doit être une puissance de 2, à partir de 4.")
    if k > len(LETTERS):
        raise ValueError(f"Au plus {len(LETTERS)} facteurs pour un plan fractionnaire.")
    if k <= base:
        raise ValueError(f"{runs} essais suffisent pour le plan complet de {k} facteurs.")
    if k > runs - 1:
        raise ValueError(f"{runs} essais permettent d'étudier au plus {runs - 1} facteurs.")
    if (k, runs) in _STANDARD_GENERATORS:
        return list(_STANDARD_GENERATORS[(k, runs)])
    return [
        "".join(LETTERS[bit] for bit in range(base) if word >> bit & 1)
        for word in _search_generators(k, base)
    ]


def _parse_generators(generators: list[str], base: int) -> list[int]:
    words = []
    for text in generators:
        letters = text.upper().split("=")[-1].strip()
        if len(set(letters)) < 2 or any(letter not in LETTERS[:base] for letter in letters):
            raise ValueError(
                f"Générateur invalide : {text}. Combinez au moins deux lettres parmi {LETTERS[:base]}."
            )
        words.append(sum(1 << LETTERS.index(letter) for letter in set(letters)))
    if len(set(words)) != len(words):
        raise ValueError("Deux facteurs ne peuvent pas avoir le même générateur.")
    return words


def fractional_factorial(
    factors: list[FactorSpec],
    *,
    runs: int,
    generators: list[str] | None = None,
    center_points: int = 0,
    randomize: bool = True,
    seed: int = 2026,
    blocks: int = 1,
) -> DesignResult:
    """Plan fractionnaire à deux niveaux 2^(k-p) avec sa résolution."""
    names = _factor_columns(factors)
    k = len(names)
    chosen = generators or fractional_generators(k, runs)
    base = int(np.log2(runs))
    if len(chosen) != k - base:
        raise ValueError(f"Il faut {k - base} générateur(s) pour {k} facteurs en {runs} essais.")
    words = _parse_generators(chosen, base)
    basis = np.array([row[::-1] for row in product([-1.0, 1.0], repeat=base)])
    columns = [basis[:, i] for i in range(base)]
    columns += [basis[:, [i for i in range(base) if word >> i & 1]].prod(axis=1) for word in words]
    pattern = word_length_pattern([1 << i for i in range(base)] + words, base)
    resolution = next(index + 3 for index, count in enumerate(pattern) if count)
    coded = pd.DataFrame(np.column_stack(columns), columns=names)
    return _finish(
        coded,
        factors,
        center_points=center_points,
        randomize=randomize,
        seed=seed,
        blocks=blocks,
        metadata={
            "plan_type": "fractional_factorial",
            "name": f"Plan fractionnaire {runs} essais, résolution {_ROMAN.get(resolution, resolution)}",
            "base_runs": runs,
            "generators": [f"{LETTERS[base + i]}={text}" for i, text in enumerate(chosen)],
            "resolution": resolution,
        },
    )


def _finish(
    coded: pd.DataFrame,
    factors: list[FactorSpec],
    *,
    center_points: int,
    randomize: bool,
    seed: int,
    blocks: int,
    metadata: dict,
) -> DesignResult:
    if center_points > 0:
        if any(factor.kind == "categorical" for factor in factors):
            raise ValueError("Les points centraux nécessitent des facteurs quantitatifs.")
        center = pd.DataFrame(np.zeros((center_points, coded.shape[1])), columns=coded.columns)
        coded = pd.concat([coded, center], ignore_index=True)
    physical = map_coded_to_physical(coded, factors)
    physical, coded = _randomize_and_annotate(
        physical, coded, randomize=randomize, seed=seed, blocks=blocks
    )
    return DesignResult(
        physical,
        coded,
        {
            **metadata,
            "runs": len(physical),
            "center_points": center_points,
            "randomized": randomize,
            "seed": seed,
            "blocks": blocks,
        },
    )


def _paley_character(q: int) -> np.ndarray:
    """Matrice de Jacobsthal : caractère quadratique des différences dans le corps à q éléments."""
    if q == 9:
        elements = list(product(range(3), repeat=2))  # a + b·i avec i² = -1 modulo 3

        def difference(x, y):
            return ((x[0] - y[0]) % 3, (x[1] - y[1]) % 3)

        squares = {((a * a - b * b) % 3, (2 * a * b) % 3) for a, b in elements if (a, b) != (0, 0)}
        zero = (0, 0)
    else:
        elements = list(range(q))

        def difference(x, y):
            return (x - y) % q

        squares = {(x * x) % q for x in range(1, q)}
        zero = 0
    return np.array(
        [
            [
                0 if difference(x, y) == zero else (1 if difference(x, y) in squares else -1)
                for y in elements
            ]
            for x in elements
        ]
    )


_PLACKETT_BURMAN_RUNS = (12, 20, 24, 44, 48)


def plackett_burman_matrix(runs: int) -> np.ndarray:
    if runs in _PLACKETT_BURMAN_RUNS:
        core = _paley_character(runs - 1) - np.eye(runs - 1, dtype=int)
        return np.vstack([core, np.ones((1, runs - 1), dtype=int)])
    if runs in (4, 8, 16, 32, 64):
        return _sylvester_hadamard(runs)[:, 1:]
    raise ValueError(
        "Nombre d'essais disponible : 4, 8, 12, 16, 20, 24, 32, 44, 48 ou 64."
    )


def plackett_burman(
    factors: list[FactorSpec],
    *,
    runs: int | None = None,
    center_points: int = 0,
    randomize: bool = True,
    seed: int = 2026,
    blocks: int = 1,
) -> DesignResult:
    """Plan de Plackett-Burman : effets principaux seulement."""
    names = _factor_columns(factors)
    k = len(names)
    available = sorted({*_PLACKETT_BURMAN_RUNS, 8, 16, 32, 64})
    if runs is None:
        # Un essai de plus que de coefficients ne suffit pas : on garde de quoi estimer l'erreur.
        runs = next((count for count in available if count >= max(12, k + 4)), 64)
    if k > runs - 1:
        raise ValueError(f"{runs} essais permettent d'étudier au plus {runs - 1} facteurs.")
    coded = pd.DataFrame(plackett_burman_matrix(runs)[:, :k], columns=names, dtype=float)
    return _finish(
        coded,
        factors,
        center_points=center_points,
        randomize=randomize,
        seed=seed,
        blocks=blocks,
        metadata={
            "plan_type": "plackett_burman",
            "name": f"Plan de Plackett-Burman {runs} essais",
            "base_runs": runs,
            "resolution": 3,
        },
    )


_CONFERENCE_ORDERS = {4: 3, 6: 5, 8: 7, 10: 9, 12: 11, 14: 13, 18: 17, 20: 19, 24: 23}


def _conference_matrix(order: int) -> np.ndarray:
    q = _CONFERENCE_ORDERS[order]
    jacobsthal = _paley_character(q)
    matrix = np.zeros((order, order), dtype=int)
    matrix[0, 1:] = 1
    matrix[1:, 0] = 1 if q % 4 == 1 else -1
    matrix[1:, 1:] = jacobsthal
    return matrix


def definitive_screening(
    factors: list[FactorSpec],
    *,
    extra_factors: int = 2,
    center_points: int = 1,
    randomize: bool = True,
    seed: int = 2026,
    blocks: int = 1,
) -> DesignResult:
    """Criblage définitif : trois niveaux, effets principaux séparés des effets d'ordre 2.

    ``extra_factors`` ajoute des essais, comme si le plan avait des facteurs en plus,
    ce qui permet d'estimer l'erreur.
    """
    names = _factor_columns(factors)
    k = len(names)
    if any(factor.kind == "categorical" for factor in factors):
        raise ValueError("Un criblage définitif nécessite uniquement des facteurs quantitatifs.")
    if k < 3:
        raise ValueError("Un criblage définitif nécessite au moins trois facteurs.")
    order = next((size for size in sorted(_CONFERENCE_ORDERS) if size >= k + extra_factors), None)
    if order is None:
        raise ValueError(f"Au plus {max(_CONFERENCE_ORDERS) - extra_factors} facteurs.")
    conference = _conference_matrix(order)[:, :k]
    coded = pd.DataFrame(np.vstack([conference, -conference]), columns=names, dtype=float)
    return _finish(
        coded,
        factors,
        center_points=max(1, int(center_points)),
        randomize=randomize,
        seed=seed,
        blocks=blocks,
        metadata={"plan_type": "definitive_screening", "name": "Criblage définitif"},
    )


def fold_over(result: DesignResult, factors: list[FactorSpec], *, seed: int = 2026) -> DesignResult:
    """Ajoute le plan en miroir, dans un second bloc, pour séparer les effets principaux."""
    names = [factor.name for factor in factors]
    first = result.coded_design.sort_values("RunOrder")[names].reset_index(drop=True)
    second = -first.iloc[np.random.default_rng(seed).permutation(len(first))]
    coded = pd.concat([first, second], ignore_index=True)
    physical = map_coded_to_physical(coded, factors)
    n = len(first)
    for frame in (physical, coded):
        frame.insert(0, "StdOrder", np.arange(1, 2 * n + 1))
        frame.insert(1, "RunOrder", np.arange(1, 2 * n + 1))
        frame.insert(2, "Block", np.repeat([1, 2], n))
    metadata = {
        **result.metadata,
        "name": f"{result.metadata.get('name', 'Plan')} avec repliement",
        "runs": 2 * n,
        "blocks": 2,
        "folded": True,
    }
    metadata.pop("resolution", None)
    metadata.pop("generators", None)
    return DesignResult(physical, coded, metadata)


def alias_structure(coded: pd.DataFrame, *, max_order: int = 2) -> pd.DataFrame:
    """Corrélations entre effets d'un plan codé -1/+1 : ce que l'on ne peut pas distinguer.

    ``Confondu_avec`` liste les effets impossibles à séparer, ``Partiellement_avec`` ceux
    qui se mélangent en partie.
    """
    corners = coded[(coded != 0).any(axis=1)]
    terms = [term for order in range(1, max_order + 1) for term in combinations(coded.columns, order)]
    values = np.column_stack([corners[list(term)].prod(axis=1).to_numpy(float) for term in terms])
    centred = values - values.mean(axis=0)
    norms = np.linalg.norm(centred, axis=0)
    # Un produit constant est une relation de définition : il se confond avec la moyenne.
    safe = np.where(norms > 1e-9, norms, 1.0)
    correlation = (centred / safe).T @ (centred / safe)
    labels = [" × ".join(term) for term in terms]
    rows = []
    for i, label in enumerate(labels):
        full = [
            ("" if correlation[i, j] > 0 else "−") + labels[j]
            for j in range(len(terms))
            if j != i and abs(correlation[i, j]) > 0.999
        ]
        partial = [
            f"{labels[j]} ({correlation[i, j]:+.2f})"
            for j in range(len(terms))
            if j != i and 0.001 < abs(correlation[i, j]) <= 0.999
        ]
        if norms[i] <= 1e-9:
            full.insert(0, "moyenne")
        rows.append(
            {
                "Effet": label,
                "Ordre": len(terms[i]),
                "Confondu_avec": ", ".join(full),
                "Partiellement_avec": ", ".join(partial),
            }
        )
    return pd.DataFrame(rows)
