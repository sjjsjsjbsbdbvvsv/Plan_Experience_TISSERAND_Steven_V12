"""Plans pour facteurs difficiles à changer (parcelles divisées)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .designs import DesignResult, FactorSpec

_SUPPORTED = {"factorial_full", "fractional_factorial"}


def split_plot_design(
    result: DesignResult,
    factors: list[FactorSpec],
    *,
    replicates: int = 2,
    randomize: bool = True,
    seed: int = 2026,
) -> DesignResult:
    """Regroupe les essais pour ne changer les facteurs difficiles qu'entre deux groupes.

    Chaque groupe (colonne ``WholePlot``) correspond à un vrai réglage des facteurs
    difficiles : il faut refaire ce réglage même si deux groupes voisins ont le même.
    """
    hard = [factor.name for factor in factors if factor.hard_to_change]
    if not hard:
        raise ValueError("Indiquez au moins un facteur difficile à changer.")
    if len(hard) == len(factors):
        raise ValueError("Gardez au moins un facteur facile à changer dans le plan.")
    if result.metadata.get("plan_type") not in _SUPPORTED:
        raise ValueError(
            "Les facteurs difficiles à changer sont pris en charge pour les plans factoriels "
            "complets et fractionnaires. Choisissez l'un de ces plans ou décochez l'option."
        )
    if result.metadata.get("center_points") or result.metadata.get("blocks", 1) > 1:
        raise ValueError(
            "Avec un facteur difficile à changer, retirez les points centraux et les blocs."
        )
    if replicates < 2:
        raise ValueError(
            "Chaque réglage difficile doit être refait au moins deux fois pour pouvoir conclure."
        )

    names = [factor.name for factor in factors]
    coded = result.coded_design.sort_values("StdOrder")[names].reset_index(drop=True)
    physical = result.design.sort_values("StdOrder")[names].reset_index(drop=True)
    groups = coded.groupby(hard, sort=False).ngroup().to_numpy()
    if len(np.unique(np.bincount(groups))) > 1 or np.bincount(groups)[0] < 2:
        raise ValueError(
            "Ce plan ne se répartit pas également entre les réglages difficiles. "
            "Augmentez le nombre d'essais."
        )

    rng = np.random.default_rng(seed)
    count = int(groups.max()) + 1
    order: list[int] = []
    replicate_values: list[int] = []
    plots: list[int] = []
    for replicate in range(replicates):
        # Chaque répétition contient une fois chaque réglage difficile, dans un ordre tiré au sort.
        for position, group in enumerate(rng.permutation(count) if randomize else range(count)):
            rows = np.flatnonzero(groups == group)
            order.extend(rng.permutation(rows) if randomize else rows)
            replicate_values.extend([replicate + 1] * len(rows))
            plots.extend([replicate * count + position + 1] * len(rows))

    frames = []
    standard = np.array(order) + 1 + (np.array(replicate_values) - 1) * len(coded)
    for frame in (physical, coded):
        arranged = frame.iloc[order].reset_index(drop=True)
        arranged.insert(0, "StdOrder", standard)
        arranged.insert(1, "RunOrder", np.arange(1, len(arranged) + 1))
        arranged.insert(2, "Block", 1)
        arranged.insert(3, "WholePlot", plots)
        arranged["Replicate"] = replicate_values
        frames.append(arranged)
    return DesignResult(
        frames[0],
        frames[1],
        {
            **result.metadata,
            "name": f"{result.metadata.get('name', 'Plan factoriel')}, facteurs difficiles regroupés",
            "split_plot": True,
            "hard_factors": hard,
            "whole_plots": count * replicates,
            "replicates": replicates,
            "runs": len(order),
            "randomized": randomize,
            "seed": seed,
        },
    )


def setting_changes(design: pd.DataFrame, factor: str) -> int:
    """Nombre de fois où un facteur change de valeur en suivant l'ordre des essais."""
    values = design.sort_values("RunOrder")[factor].to_numpy()
    return int(np.sum(values[1:] != values[:-1]))
