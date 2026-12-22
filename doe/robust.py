"""Analyse robuste : signal/bruit de Taguchi, tableaux de réponse et dispersion."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

SignalGoal = Literal["larger", "smaller", "nominal", "nominal_mean"]


def signal_to_noise(measurements: pd.DataFrame | np.ndarray, goal: SignalGoal) -> np.ndarray:
    """Rapport signal/bruit de chaque ligne, en décibels. Plus il est grand, mieux c'est.

    ``larger`` : le plus grand est le meilleur. ``smaller`` : le plus petit est le meilleur.
    ``nominal`` : viser une valeur, dispersion seule. ``nominal_mean`` : viser une valeur
    quand la dispersion augmente avec la moyenne.
    """
    values = np.asarray(measurements, dtype=float)
    if values.ndim != 2:
        raise ValueError("Donnez une ligne par réglage et une colonne par mesure.")
    if goal == "larger":
        if np.any(values <= 0):
            raise ValueError("« Plus grand est meilleur » exige des mesures strictement positives.")
        return -10 * np.log10(np.mean(1 / values**2, axis=1))
    if goal == "smaller":
        if np.any(values < 0):
            raise ValueError("« Plus petit est meilleur » exige des mesures positives ou nulles.")
        squares = np.mean(values**2, axis=1)
        if np.any(squares == 0):
            raise ValueError("Une ligne ne contient que des zéros : le rapport n'est pas défini.")
        return -10 * np.log10(squares)
    if goal not in ("nominal", "nominal_mean"):
        raise ValueError(f"Objectif inconnu : {goal}")
    if values.shape[1] < 2:
        raise ValueError("Viser une valeur demande au moins deux mesures par réglage.")
    variance = np.var(values, axis=1, ddof=1)
    if np.any(variance == 0):
        raise ValueError("Une ligne n'a aucune dispersion : le rapport n'est pas défini.")
    if goal == "nominal":
        return -10 * np.log10(variance)
    mean = np.mean(values, axis=1)
    if np.any(mean == 0):
        raise ValueError("Une moyenne est nulle : le rapport n'est pas défini.")
    return 10 * np.log10(mean**2 / variance)


def summarize_replicates(
    data: pd.DataFrame, factors: list[str], response: str, goal: SignalGoal
) -> pd.DataFrame:
    """Résume les répétitions de chaque réglage : moyenne, ln(écart-type) et signal/bruit."""
    values = data[[*factors, response]].copy()
    values[response] = pd.to_numeric(values[response], errors="coerce")
    groups = values.dropna().groupby(factors, sort=False)[response]
    counts = groups.size()
    if counts.nunique() > 1:
        raise ValueError("Chaque réglage doit avoir le même nombre de mesures.")
    measurements = np.vstack([group.to_numpy() for _, group in groups])
    table = counts.index.to_frame(index=False)
    table["Moyenne"] = measurements.mean(axis=1)
    if measurements.shape[1] > 1:
        deviation = measurements.std(axis=1, ddof=1)
        # Un écart-type nul vient d'une mesure trop peu fine : son logarithme n'existe pas.
        table["Ln_ecart_type"] = np.log(np.where(deviation > 0, deviation, np.nan))
    table["Signal_bruit"] = signal_to_noise(measurements, goal)
    return table


def response_table(data: pd.DataFrame, factors: list[str], column: str) -> pd.DataFrame:
    """Moyenne par niveau, écart entre le meilleur et le pire niveau, et rang de chaque facteur."""
    rows = []
    for factor in factors:
        means = data.groupby(factor, sort=True)[column].mean()
        row = {"Facteur": factor}
        row.update({f"Niveau_{index + 1}": value for index, value in enumerate(means)})
        row["Delta"] = float(means.max() - means.min())
        rows.append(row)
    table = pd.DataFrame(rows)
    delta = table.pop("Delta")
    table["Delta"] = delta
    table["Rang"] = delta.rank(ascending=False, method="first").astype(int)
    return table
