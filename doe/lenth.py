"""Méthode de Lenth : repérer les effets importants d'un plan sans répétition."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(slots=True)
class LenthResult:
    pseudo_error: float
    margin: float
    simultaneous_margin: float
    degrees_of_freedom: float
    effects: pd.DataFrame

    def is_significant(self, term: str) -> bool:
        rows = self.effects[self.effects["Terme"] == term]
        return bool(not rows.empty and rows["Important"].iloc[0])


def lenth_analysis(effects: dict[str, float], alpha: float = 0.05) -> LenthResult:
    """Compare chaque effet à une erreur estimée sur les effets les plus faibles."""
    values = np.array(list(effects.values()), dtype=float)
    if len(values) < 3:
        raise ValueError("La méthode de Lenth demande au moins trois effets.")
    sizes = np.abs(values)
    first = 1.5 * np.median(sizes)
    retained = sizes[sizes < 2.5 * first]
    pseudo_error = 1.5 * float(np.median(retained)) if len(retained) else 0.0
    degrees = len(values) / 3
    margin = float(stats.t.ppf(1 - alpha / 2, degrees)) * pseudo_error
    simultaneous = (
        float(stats.t.ppf((1 + (1 - alpha) ** (1 / len(values))) / 2, degrees)) * pseudo_error
    )
    table = pd.DataFrame({"Terme": list(effects), "Effet": values})
    table["Important"] = sizes > margin
    table["Tres_probable"] = sizes > simultaneous
    order = np.argsort(-sizes, kind="stable")
    return LenthResult(
        pseudo_error, margin, simultaneous, degrees, table.iloc[order].reset_index(drop=True)
    )
