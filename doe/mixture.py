"""Plans de mélange : les facteurs sont des proportions dont la somme vaut 1."""

from __future__ import annotations

from itertools import combinations, product
from typing import Literal

import numpy as np
import pandas as pd

from .designs import DesignResult, FactorSpec, _factor_columns, _randomize_and_annotate

MixtureKind = Literal["lattice", "centroid", "vertices"]


def mixture_bounds(components: list[FactorSpec]) -> tuple[np.ndarray, np.ndarray]:
    """Limites basse et haute de chaque composant, resserrées à ce que la somme permet."""
    low = np.array([float(component.low) for component in components])
    high = np.array([float(component.high) for component in components])
    if np.any(low < -1e-12) or np.any(high > 1 + 1e-12) or np.any(low >= high):
        raise ValueError("Chaque proportion doit aller d'un minimum à un maximum entre 0 et 1.")
    if low.sum() >= 1 - 1e-12 or high.sum() <= 1 + 1e-12:
        raise ValueError("Ces limites ne laissent aucun mélange dont la somme vaut 1.")
    return (
        np.maximum(low, 1 - (high.sum() - high)),
        np.minimum(high, 1 - (low.sum() - low)),
    )


def extreme_vertices(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Sommets du domaine autorisé."""
    count = len(low)
    points = []
    for free in range(count):
        others = [index for index in range(count) if index != free]
        for corner in product(*((low[index], high[index]) for index in others)):
            rest = 1 - sum(corner)
            if low[free] - 1e-9 <= rest <= high[free] + 1e-9:
                point = np.empty(count)
                point[others] = corner
                point[free] = rest
                points.append(point)
    return np.unique(np.round(points, 10), axis=0)


def _edge_midpoints(vertices: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Milieux des arêtes : deux sommets partageant assez de limites atteintes."""
    count = vertices.shape[1]
    at_bound = np.hstack([np.isclose(vertices, low), np.isclose(vertices, high)])
    points = [
        (vertices[first] + vertices[second]) / 2
        for first, second in combinations(range(len(vertices)), 2)
        if (at_bound[first] & at_bound[second]).sum() >= count - 2
    ]
    return np.array(points).reshape(-1, count)


def _lattice(count: int, degree: int) -> np.ndarray:
    rows = [row for row in product(range(degree + 1), repeat=count) if sum(row) == degree]
    return np.array(rows[::-1], dtype=float) / degree


def _centroid(count: int) -> np.ndarray:
    rows = []
    for size in range(1, count + 1):
        for members in combinations(range(count), size):
            row = np.zeros(count)
            row[list(members)] = 1 / size
            rows.append(row)
    return np.array(rows)


def mixture_design(
    components: list[FactorSpec],
    *,
    kind: MixtureKind = "lattice",
    degree: int = 2,
    interior_points: bool = True,
    replicates: int = 1,
    randomize: bool = True,
    seed: int = 2026,
) -> DesignResult:
    """Construit un plan de mélange.

    Les plans ``lattice`` et ``centroid`` acceptent des minimums mais pas de maximum serré.
    ``vertices`` accepte toutes les limites. ``interior_points`` ajoute le mélange central et
    des points à mi-chemin entre lui et chaque sommet.
    """
    names = _factor_columns(components)
    count = len(names)
    if not 2 <= count <= 8:
        raise ValueError("Un plan de mélange accepte de 2 à 8 composants.")
    if any(component.kind != "quantitative" for component in components):
        raise ValueError("Les composants d'un mélange sont des facteurs quantitatifs.")
    if replicates < 1:
        raise ValueError("Le nombre de répétitions doit être supérieur ou égal à 1.")
    low, high = mixture_bounds(components)
    if kind == "vertices":
        vertices = extreme_vertices(low, high)
        points = np.vstack([vertices, _edge_midpoints(vertices, low, high)])
    else:
        reachable = low + (1 - low.sum())
        if np.any(high < reachable - 1e-9):
            raise ValueError("Avec des maximums serrés, choisissez le plan par sommets du domaine.")
        if kind == "lattice":
            if not 1 <= degree <= 4:
                raise ValueError("Le degré du réseau doit être compris entre 1 et 4.")
            pseudo = _lattice(count, degree)
        elif kind == "centroid":
            pseudo = _centroid(count)
        else:
            raise ValueError(f"Plan de mélange inconnu : {kind}")
        points = low + pseudo * (1 - low.sum())
        vertices = low + np.eye(count) * (1 - low.sum())
    if interior_points:
        center = vertices.mean(axis=0)
        points = np.vstack([points, center, (vertices + center) / 2])
    points = np.unique(np.round(points, 10), axis=0)

    physical = pd.DataFrame(np.tile(points, (replicates, 1)), columns=names)
    if replicates > 1:
        physical["Replicate"] = np.repeat(np.arange(1, replicates + 1), len(points))
    physical, coded = _randomize_and_annotate(
        physical, physical.copy(), randomize=randomize, seed=seed
    )
    return DesignResult(
        physical,
        coded,
        {
            "name": "Plan de mélange",
            "plan_type": "mixture",
            "mixture_kind": kind,
            "mixture_factors": names,
            "runs": len(physical),
            "replicates": replicates,
            "center_points": 0,
            "randomized": randomize,
            "seed": seed,
            "blocks": 1,
        },
    )
