from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd


@dataclass(slots=True)
class DesignValidation:
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    column_balance: pd.DataFrame = field(default_factory=pd.DataFrame)
    pairwise_balance: pd.DataFrame = field(default_factory=pd.DataFrame)


def _factor_only(df: pd.DataFrame) -> pd.DataFrame:
    excluded = {"StdOrder", "RunOrder", "Block", "WholePlot", "Replicate", "CenterPoint"}
    return df[[column for column in df.columns if column not in excluded]].copy()


def validate_design(
    design: pd.DataFrame,
    *,
    require_pairwise_balance: bool = True,
    tolerance: float = 1e-10,
) -> DesignValidation:
    """Contrôle l'équilibre, l'orthogonalité deux à deux et le rang du plan.

    Cette validation est volontairement générique : elle fonctionne avec des plans à
    deux niveaux, trois niveaux et niveaux mixtes. Un plan de surface de réponse n'est
    pas nécessairement équilibré au sens d'une table orthogonale ; dans ce cas, passez
    ``require_pairwise_balance=False`` et interprétez les avertissements.
    """

    factors = _factor_only(design)
    errors: list[str] = []
    warnings: list[str] = []
    balance_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    if factors.empty:
        return DesignValidation(False, ["Le plan ne contient aucun facteur."], [], {})
    if factors.isna().any().any():
        errors.append("Le plan contient des niveaux manquants.")
    if factors.duplicated().all():
        errors.append("Toutes les lignes du plan sont dupliquées.")

    for column in factors.columns:
        counts = factors[column].value_counts(dropna=False).sort_index()
        expected = len(factors) / max(1, len(counts))
        maximum_deviation = float(np.max(np.abs(counts.values - expected)))
        balanced = bool(maximum_deviation <= tolerance)
        balance_rows.append(
            {
                "Facteur": column,
                "Niveaux": len(counts),
                "Effectif_min": int(counts.min()),
                "Effectif_max": int(counts.max()),
                "Equilibré": balanced,
            }
        )
        if not balanced:
            message = f"Le facteur '{column}' n'est pas équilibré entre ses niveaux."
            if require_pairwise_balance:
                errors.append(message)
            else:
                warnings.append(message)

    for first, second in combinations(factors.columns, 2):
        table = pd.crosstab(factors[first], factors[second], dropna=False)
        values = table.to_numpy(dtype=float)
        expected = len(factors) / max(1, values.size)
        max_deviation = float(np.max(np.abs(values - expected)))
        balanced = bool(max_deviation <= tolerance)
        pair_rows.append(
            {
                "Facteur_1": first,
                "Facteur_2": second,
                "Combinaisons": values.size,
                "Effectif_min": int(values.min()),
                "Effectif_max": int(values.max()),
                "Orthogonal_2a2": balanced,
            }
        )
        if not balanced:
            message = f"Les facteurs '{first}' et '{second}' ne sont pas équilibrés deux à deux."
            if require_pairwise_balance:
                errors.append(message)
            else:
                warnings.append(message)

    encoded = pd.get_dummies(factors.astype("category"), drop_first=True, dtype=float)
    matrix = np.column_stack([np.ones(len(encoded)), encoded.to_numpy(dtype=float)])
    rank = int(np.linalg.matrix_rank(matrix))
    columns = int(matrix.shape[1])
    condition_number = float(np.linalg.cond(matrix)) if matrix.size else np.nan
    if rank < columns:
        warnings.append(
            "La matrice de codage du plan est de rang réduit : certaines colonnes sont redondantes."
        )

    metrics = {
        "runs": len(factors),
        "factors": len(factors.columns),
        "unique_runs": int(len(factors.drop_duplicates())),
        "encoded_rank": rank,
        "encoded_columns": columns,
        "condition_number": condition_number,
    }
    return DesignValidation(
        is_valid=not errors,
        errors=list(dict.fromkeys(errors)),
        warnings=list(dict.fromkeys(warnings)),
        metrics=metrics,
        column_balance=pd.DataFrame(balance_rows),
        pairwise_balance=pd.DataFrame(pair_rows),
    )


def two_level_orthogonality_metrics(design: pd.DataFrame) -> dict[str, Any]:
    factors = _factor_only(design)
    values = factors.to_numpy(dtype=float)
    unique = set(np.unique(values).tolist())
    if unique == {1.0, 2.0}:
        values = np.where(values == 1, -1.0, 1.0)
    elif not unique.issubset({-1.0, 1.0}):
        raise ValueError("Le plan n'est pas un plan à deux niveaux codé -1/+1 ou 1/2.")

    gram = values.T @ values
    off_diagonal = gram - np.diag(np.diag(gram))
    return {
        "column_sums": values.sum(axis=0),
        "gram_matrix": gram,
        "max_cross_product": float(np.max(np.abs(off_diagonal))) if off_diagonal.size else 0.0,
        "orthogonal": bool(np.allclose(off_diagonal, 0.0)),
        "balanced": bool(np.allclose(values.sum(axis=0), 0.0)),
    }
