from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, product
from typing import Any, Iterable, Literal

import numpy as np
import pandas as pd

from .blocking import assign_blocks

FactorKind = Literal["quantitative", "integer", "categorical"]


@dataclass(slots=True)
class FactorSpec:
    """Description d'un facteur du plan d'expériences."""

    name: str
    kind: FactorKind = "quantitative"
    low: float | str = -1.0
    high: float | str = 1.0
    center: float | None = None
    levels: list[Any] = field(default_factory=list)
    unit: str = ""
    hard_to_change: bool = False

    def physical_levels(self, count: int | None = None) -> list[Any]:
        if self.levels:
            return list(self.levels)
        if self.kind == "categorical":
            return [self.low, self.high]
        if count is None or count <= 2:
            return [self.low, self.high]
        return np.linspace(float(self.low), float(self.high), count).tolist()

    def midpoint(self) -> Any:
        if self.center is not None:
            return self.center
        if self.kind in {"quantitative", "integer"}:
            return (float(self.low) + float(self.high)) / 2.0
        levels = self.physical_levels()
        return levels[len(levels) // 2]


@dataclass(slots=True)
class DesignResult:
    design: pd.DataFrame
    coded_design: pd.DataFrame
    metadata: dict[str, Any]


def _sylvester_hadamard(order: int) -> np.ndarray:
    if order < 1 or order & (order - 1):
        raise ValueError("L'ordre d'une matrice de Hadamard de Sylvester doit être une puissance de 2.")
    matrix = np.array([[1]], dtype=int)
    while matrix.shape[0] < order:
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    return matrix


def _factor_columns(factors: Iterable[FactorSpec]) -> list[str]:
    names = [factor.name.strip() for factor in factors]
    if any(not name for name in names):
        raise ValueError("Chaque facteur doit avoir un nom non vide.")
    if len(names) != len(set(names)):
        raise ValueError("Les noms des facteurs doivent être uniques.")
    return names


def _randomize_and_annotate(
    physical: pd.DataFrame,
    coded: pd.DataFrame,
    *,
    randomize: bool,
    seed: int,
    blocks: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(physical)
    standard_order = np.arange(1, n + 1)
    rng = np.random.default_rng(seed)
    blocks = max(1, int(blocks))
    if blocks == 1:
        block_values = np.ones(n, dtype=int)
        permutation = rng.permutation(n) if randomize else np.arange(n)
    else:
        # Les blocs sont définis sur le plan lui-même, puis les essais sont tirés au
        # sort à l'intérieur de chaque bloc et les blocs réalisés l'un après l'autre.
        replicates = coded["Replicate"] if "Replicate" in coded.columns else None
        block_values = assign_blocks(
            coded.drop(columns="Replicate", errors="ignore"), blocks, rng, replicates
        )
        if randomize:
            block_values = (rng.permutation(blocks) + 1)[block_values - 1]
        within = rng.permutation(n) if randomize else np.arange(n)
        permutation = np.lexsort((within, block_values))

    physical = physical.iloc[permutation].reset_index(drop=True)
    coded = coded.iloc[permutation].reset_index(drop=True)
    for frame in (physical, coded):
        frame.insert(0, "StdOrder", standard_order[permutation])
        frame.insert(1, "RunOrder", np.arange(1, n + 1))
        frame.insert(2, "Block", block_values[permutation])
    return physical, coded


def code_physical(physical: pd.DataFrame, factors: list[FactorSpec]) -> pd.DataFrame:
    """Code les facteurs quantitatifs entre -1 (bas) et +1 (haut).

    C'est exactement la conversion utilisée pour prédire. Les matrices de construction
    (1/2/3 pour Taguchi, ±alpha pour un CCD) ne conviennent pas à l'ajustement. Les
    facteurs catégoriels gardent leurs libellés.
    """
    coded = physical.copy()
    for factor in factors:
        if factor.kind == "categorical":
            continue
        low, high = float(factor.low), float(factor.high)
        values = pd.to_numeric(coded[factor.name]).astype(float)
        coded[factor.name] = (values - (low + high) / 2.0) / ((high - low) / 2.0)
    return coded


def map_coded_to_physical(coded: pd.DataFrame, factors: list[FactorSpec]) -> pd.DataFrame:
    physical = pd.DataFrame(index=coded.index)
    for factor in factors:
        values = coded[factor.name]
        if factor.kind == "categorical":
            levels = factor.physical_levels()
            unique_codes = sorted(pd.unique(values))
            if len(levels) < len(unique_codes):
                raise ValueError(
                    f"Le facteur '{factor.name}' nécessite {len(unique_codes)} niveaux, "
                    f"mais seulement {len(levels)} ont été fournis."
                )
            mapping = {code: levels[index] for index, code in enumerate(unique_codes)}
            physical[factor.name] = values.map(mapping)
            continue

        low = float(factor.low)
        high = float(factor.high)
        center = factor.midpoint()
        unique_codes = sorted(pd.unique(values))

        if set(np.round(unique_codes, 12)).issubset({-1.0, 0.0, 1.0}):
            # Les essais bas et haut respectent toujours les bornes saisies, même si le
            # centre n'est pas exactement au milieu.
            physical[factor.name] = np.interp(
                values.astype(float), [-1.0, 0.0, 1.0], [low, float(center), high]
            )
        elif min(unique_codes) >= 1 and all(float(code).is_integer() for code in unique_codes):
            levels = factor.physical_levels(len(unique_codes))
            mapping = {code: levels[index] for index, code in enumerate(unique_codes)}
            physical[factor.name] = values.map(mapping)
        else:
            minimum = float(np.min(values))
            maximum = float(np.max(values))
            if np.isclose(maximum, minimum):
                physical[factor.name] = float(center)
            else:
                physical[factor.name] = low + (values - minimum) * (high - low) / (maximum - minimum)

        if factor.kind == "integer":
            physical[factor.name] = physical[factor.name].round().astype(int)

    return physical


def full_factorial(
    factors: list[FactorSpec],
    *,
    center_points: int = 0,
    randomize: bool = True,
    seed: int = 2026,
    blocks: int = 1,
) -> DesignResult:
    names = _factor_columns(factors)
    levels = [factor.physical_levels() for factor in factors]
    if any(len(values) < 2 for values in levels):
        raise ValueError("Chaque facteur doit posséder au moins deux niveaux.")

    physical = pd.DataFrame(list(product(*levels)), columns=names)
    coded = pd.DataFrame(index=physical.index)
    for factor, values in zip(factors, levels):
        if len(values) == 2:
            mapping = {values[0]: -1, values[1]: 1}
        else:
            encoded = np.linspace(-1, 1, len(values))
            mapping = dict(zip(values, encoded))
        coded[factor.name] = physical[factor.name].map(mapping)

    if center_points > 0:
        if any(factor.kind == "categorical" for factor in factors) or any(
            len(values) != 2 for values in levels
        ):
            raise ValueError("Les points centraux nécessitent des facteurs quantitatifs à deux niveaux.")
        center = pd.DataFrame(0.0, index=range(center_points), columns=names)
        coded = pd.concat([coded.astype(float), center], ignore_index=True)
        physical = map_coded_to_physical(coded, factors)

    physical, coded = _randomize_and_annotate(
        physical, coded, randomize=randomize, seed=seed, blocks=blocks
    )
    return DesignResult(
        design=physical,
        coded_design=coded,
        metadata={
            "plan_type": "factorial_full",
            "name": "Plan factoriel complet",
            "runs": len(physical),
            "center_points": center_points,
            "randomized": randomize,
            "seed": seed,
            "blocks": blocks,
        },
    )


def hadamard_screening(
    factors: list[FactorSpec],
    *,
    runs: int | None = None,
    randomize: bool = True,
    seed: int = 2026,
    center_points: int = 0,
    blocks: int = 1,
) -> DesignResult:
    names = _factor_columns(factors)
    k = len(factors)
    if runs is None:
        runs = 1
        while runs < k + 1:
            runs *= 2
    if runs & (runs - 1):
        raise ValueError("Le nombre d'essais Hadamard doit être une puissance de 2.")
    if runs < k + 1:
        raise ValueError("Le nombre d'essais est insuffisant pour le nombre de facteurs.")

    matrix = _sylvester_hadamard(runs)[:, 1 : k + 1]
    coded = pd.DataFrame(matrix, columns=names, dtype=float)
    if center_points > 0:
        center = pd.DataFrame(np.zeros((center_points, k)), columns=names)
        coded = pd.concat([coded, center], ignore_index=True)
    physical = map_coded_to_physical(coded, factors)
    physical, coded = _randomize_and_annotate(
        physical, coded, randomize=randomize, seed=seed, blocks=blocks
    )
    return DesignResult(
        design=physical,
        coded_design=coded,
        metadata={
            "plan_type": "screening_hadamard",
            "name": f"Criblage Hadamard {runs} essais",
            "runs": len(physical),
            "base_runs": runs,
            "center_points": center_points,
            "randomized": randomize,
            "seed": seed,
            "blocks": blocks,
            "resolution": "III (effets principaux priorisés)",
        },
    )


def _projective_oa_three_level(dimensions: int) -> np.ndarray:
    """Construit OA(3^d, (3^d-1)/2, 3, 2) sur GF(3)."""
    runs = np.array(list(product(range(3), repeat=dimensions)), dtype=int)
    representatives: list[np.ndarray] = []
    for vector in product(range(3), repeat=dimensions):
        vector_array = np.array(vector, dtype=int)
        if not np.any(vector_array):
            continue
        first_nonzero = int(np.flatnonzero(vector_array)[0])
        if vector_array[first_nonzero] == 2:
            vector_array = (2 * vector_array) % 3
        if vector_array[first_nonzero] == 1:
            if not any(np.array_equal(vector_array, existing) for existing in representatives):
                representatives.append(vector_array)
    columns = [(runs @ vector) % 3 for vector in representatives]
    return np.column_stack(columns) + 1


def taguchi_array(name: str) -> np.ndarray:
    normalized = name.strip().upper().replace(" ", "")
    if normalized in {"L4", "L4(2^3)"}:
        return np.where(_sylvester_hadamard(4)[:, 1:] == -1, 1, 2)
    if normalized in {"L8", "L8(2^7)"}:
        return np.where(_sylvester_hadamard(8)[:, 1:] == -1, 1, 2)
    if normalized in {"L16", "L16(2^15)"}:
        return np.where(_sylvester_hadamard(16)[:, 1:] == -1, 1, 2)
    if normalized in {"L9", "L9(3^4)"}:
        return _projective_oa_three_level(2)
    if normalized in {"L27", "L27(3^13)"}:
        return _projective_oa_three_level(3)
    if normalized in {"L18", "L18(2^1,3^7)", "L18(2^13^7)"}:
        return np.array(
            [
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 2, 2, 2, 2, 2, 2],
                [1, 1, 3, 3, 3, 3, 3, 3],
                [1, 2, 1, 1, 2, 2, 3, 3],
                [1, 2, 2, 2, 3, 3, 1, 1],
                [1, 2, 3, 3, 1, 1, 2, 2],
                [1, 3, 1, 2, 1, 3, 2, 3],
                [1, 3, 2, 3, 2, 1, 3, 1],
                [1, 3, 3, 1, 3, 2, 1, 2],
                [2, 1, 1, 3, 3, 2, 2, 1],
                [2, 1, 2, 1, 1, 3, 3, 2],
                [2, 1, 3, 2, 2, 1, 1, 3],
                [2, 2, 1, 2, 3, 1, 3, 2],
                [2, 2, 2, 3, 1, 2, 1, 3],
                [2, 2, 3, 1, 2, 3, 2, 1],
                [2, 3, 1, 3, 2, 3, 1, 2],
                [2, 3, 2, 1, 3, 1, 2, 3],
                [2, 3, 3, 2, 1, 2, 3, 1],
            ],
            dtype=int,
        )
    raise ValueError(f"Table Taguchi inconnue : {name}")


def _taguchi_columns(factors: list[FactorSpec], array: np.ndarray) -> list[int]:
    """Colonne de chaque facteur. Aucun choix ne doit manquer dans une colonne trop courte.

    La première colonne de L18 n'a que deux niveaux : elle ne peut pas porter un facteur à trois choix.
    """
    count = len(factors)
    short = int(array[:, 0].max())
    if short == int(array.max()) or all(factor.kind != "categorical" for factor in factors):
        return list(range(count))
    choices = [len(factor.physical_levels()) if factor.kind == "categorical" else 0 for factor in factors]
    if short in choices:
        first = choices.index(short)
    elif count < array.shape[1]:
        return list(range(1, count + 1))
    elif 0 in choices:
        first = choices.index(0)
    else:
        raise ValueError("Cette table demande au moins un facteur à deux niveaux.")
    others = iter(range(1, count))
    return [0 if index == first else next(others) for index in range(count)]


def taguchi_design(
    factors: list[FactorSpec],
    array_name: str,
    *,
    randomize: bool = True,
    seed: int = 2026,
    blocks: int = 1,
) -> DesignResult:
    names = _factor_columns(factors)
    array = taguchi_array(array_name)
    if len(factors) > array.shape[1]:
        raise ValueError(
            f"La table {array_name} contient {array.shape[1]} colonnes, "
            f"mais {len(factors)} facteurs ont été définis."
        )
    coded = pd.DataFrame(array[:, _taguchi_columns(factors, array)], columns=names)
    physical = map_coded_to_physical(coded, factors)
    physical, coded = _randomize_and_annotate(
        physical, coded, randomize=randomize, seed=seed, blocks=blocks
    )
    return DesignResult(
        design=physical,
        coded_design=coded,
        metadata={
            "plan_type": "taguchi",
            "name": f"Taguchi {array_name}",
            "array": array_name,
            "runs": len(physical),
            "randomized": randomize,
            "seed": seed,
            "blocks": blocks,
        },
    )


def central_composite_design(
    factors: list[FactorSpec],
    *,
    alpha_mode: Literal["face", "rotatable"] = "face",
    center_points: int = 5,
    randomize: bool = True,
    seed: int = 2026,
    blocks: int = 1,
) -> DesignResult:
    names = _factor_columns(factors)
    if any(factor.kind == "categorical" for factor in factors):
        raise ValueError("Un plan composite centré nécessite uniquement des facteurs quantitatifs.")
    k = len(factors)
    if k < 2:
        raise ValueError("Un plan composite centré nécessite au moins deux facteurs.")
    factorial = np.array(list(product([-1.0, 1.0], repeat=k)), dtype=float)
    alpha = float((2**k) ** 0.25) if alpha_mode == "rotatable" else 1.0
    axial_rows: list[np.ndarray] = []
    for index in range(k):
        positive = np.zeros(k)
        positive[index] = alpha
        axial_rows.append(positive)
        negative = np.zeros(k)
        negative[index] = -alpha
        axial_rows.append(negative)
    axial = np.array(axial_rows)
    centers = np.zeros((max(1, int(center_points)), k))
    matrix = np.vstack([factorial, axial, centers])
    coded = pd.DataFrame(matrix, columns=names)
    physical = map_coded_to_physical(coded, factors)
    physical, coded = _randomize_and_annotate(
        physical, coded, randomize=randomize, seed=seed, blocks=blocks
    )
    return DesignResult(
        design=physical,
        coded_design=coded,
        metadata={
            "plan_type": "ccd",
            "name": "Plan composite centré",
            "runs": len(physical),
            "alpha": alpha,
            "alpha_mode": alpha_mode,
            "center_points": center_points,
            "randomized": randomize,
            "seed": seed,
            "blocks": blocks,
        },
    )


def box_behnken_design(
    factors: list[FactorSpec],
    *,
    center_points: int = 5,
    randomize: bool = True,
    seed: int = 2026,
    blocks: int = 1,
) -> DesignResult:
    names = _factor_columns(factors)
    if any(factor.kind == "categorical" for factor in factors):
        raise ValueError("Un plan Box-Behnken nécessite uniquement des facteurs quantitatifs.")
    k = len(factors)
    if k < 3:
        raise ValueError("Un plan Box-Behnken nécessite au minimum trois facteurs quantitatifs.")
    rows: list[np.ndarray] = []
    for first, second in combinations(range(k), 2):
        for first_level, second_level in product([-1.0, 1.0], repeat=2):
            row = np.zeros(k)
            row[first] = first_level
            row[second] = second_level
            rows.append(row)
    rows.extend([np.zeros(k) for _ in range(max(1, int(center_points)))])
    coded = pd.DataFrame(np.array(rows), columns=names)
    physical = map_coded_to_physical(coded, factors)
    physical, coded = _randomize_and_annotate(
        physical, coded, randomize=randomize, seed=seed, blocks=blocks
    )
    return DesignResult(
        design=physical,
        coded_design=coded,
        metadata={
            "plan_type": "box_behnken",
            "name": "Plan Box-Behnken",
            "runs": len(physical),
            "center_points": center_points,
            "randomized": randomize,
            "seed": seed,
            "blocks": blocks,
        },
    )


def replicate_design(result: DesignResult, replicates: int, seed: int = 2026) -> DesignResult:
    if replicates < 1:
        raise ValueError("Le nombre de répétitions doit être supérieur ou égal à 1.")
    if replicates == 1:
        return result
    factor_columns = [
        column
        for column in result.design.columns
        if column not in {"StdOrder", "RunOrder", "Block", "WholePlot"}
    ]
    if not result.metadata.get("randomized", True):
        result = DesignResult(
            result.design.sort_values("StdOrder"),
            result.coded_design.sort_values("StdOrder"),
            result.metadata,
        )
    physical_parts = []
    coded_parts = []
    for replicate in range(1, replicates + 1):
        physical_part = result.design[factor_columns].copy()
        coded_part = result.coded_design[factor_columns].copy()
        physical_part["Replicate"] = replicate
        coded_part["Replicate"] = replicate
        physical_parts.append(physical_part)
        coded_parts.append(coded_part)
    physical = pd.concat(physical_parts, ignore_index=True)
    coded = pd.concat(coded_parts, ignore_index=True)
    physical, coded = _randomize_and_annotate(
        physical,
        coded,
        randomize=result.metadata.get("randomized", True),
        seed=seed,
        blocks=result.metadata.get("blocks", 1),
    )
    metadata = dict(result.metadata)
    metadata.update({"replicates": replicates, "runs": len(physical), "seed": seed})
    return DesignResult(physical, coded, metadata)
