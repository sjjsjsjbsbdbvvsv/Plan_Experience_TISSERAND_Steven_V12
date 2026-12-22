"""Répartition des essais en blocs et mesure de leur confusion avec les effets.

Un bloc regroupe des essais réalisés dans des conditions homogènes (même jour,
même lot matière, même opérateur). Les essais doivent y être répartis de façon que
la différence entre blocs ne se confonde pas avec l'effet d'un facteur.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

_MAX_GENERATOR_SETS = 5000


def _centred_terms(coded: pd.DataFrame) -> tuple[list[tuple[int, str]], list[np.ndarray]]:
    """Colonnes centrées de chaque terme : (ordre, nom) et matrice associée."""
    mains: dict[str, np.ndarray] = {}
    quadratics: dict[str, np.ndarray] = {}
    for name in coded.columns:
        series = coded[name]
        numeric = pd.to_numeric(series, errors="coerce")
        levels = pd.unique(series)
        if numeric.notna().all():
            values = numeric.to_numpy(dtype=float)
            span = values.max() - values.min()
            scaled = (values - (values.max() + values.min()) / 2) / (span / 2 or 1.0)
            mains[name] = scaled[:, None]
            if len(levels) > 2:
                quadratics[name] = (scaled**2)[:, None]
        else:
            mains[name] = np.column_stack([(series == level).to_numpy(float) for level in levels[1:]])

    labels: list[tuple[int, str]] = []
    matrices: list[np.ndarray] = []
    for name, matrix in mains.items():
        labels.append((1, name))
        matrices.append(matrix)
    for first, second in combinations(mains, 2):
        labels.append((2, f"{first} × {second}"))
        matrices.append(
            np.column_stack([a * b for a in mains[first].T for b in mains[second].T])
        )
    for name, matrix in quadratics.items():
        labels.append((2, f"{name}²"))
        matrices.append(matrix)
    return labels, [matrix - matrix.mean(axis=0) for matrix in matrices]


def block_confounding(coded: pd.DataFrame, blocks: np.ndarray | pd.Series) -> pd.DataFrame:
    """Part de chaque effet confondue avec les blocs (0 = séparé, 1 = totalement confondu)."""
    labels, matrices = _centred_terms(coded.reset_index(drop=True))
    block_values = np.asarray(blocks)
    rows = []
    for (order, label), matrix in zip(labels, matrices):
        share = 0.0
        for column in matrix.T:
            total = float(column @ column)
            if total <= 1e-12:
                continue
            between = sum(
                float(column[block_values == block].sum()) ** 2 / np.sum(block_values == block)
                for block in np.unique(block_values)
            )
            share = max(share, between / total)
        rows.append({"Effet": label, "Ordre": order, "Part_confondue": round(share, 6)})
    return pd.DataFrame(rows, columns=["Effet", "Ordre", "Part_confondue"])


def _generator_blocks(coded: pd.DataFrame, blocks: int) -> np.ndarray | None:
    """Blocs d'un factoriel complet 2^k : seules des interactions d'ordre élevé sont sacrifiées."""
    k = coded.shape[1]
    p = int(np.log2(blocks))
    if 2**p != blocks or len(coded) != 2**k or p >= k or len(coded.drop_duplicates()) != 2**k:
        return None
    if any(coded[name].nunique() != 2 for name in coded.columns):
        return None
    bits = np.column_stack([(coded[name] == coded[name].max()).to_numpy(int) for name in coded.columns])

    vectors = sorted(range(1, 2**k), key=lambda value: -value.bit_count())
    best: tuple[int, ...] | None = None
    best_score: tuple[int, int] | None = None
    for index, generators in enumerate(combinations(vectors, p)):
        if index >= _MAX_GENERATOR_SETS:
            break
        span = {0}
        for generator in generators:
            span |= {value ^ generator for value in span}
        if len(span) != blocks:
            continue
        weights = [value.bit_count() for value in span if value]
        score = (min(weights), -weights.count(min(weights)))
        if best_score is None or score > best_score:
            best, best_score = generators, score
    if best is None:
        return None
    assignment = np.zeros(len(coded), dtype=int)
    for position, generator in enumerate(best):
        mask = np.array([(generator >> column) & 1 for column in range(k)])
        assignment += ((bits @ mask) % 2) * 2**position
    return assignment + 1


def _exchange_blocks(coded: pd.DataFrame, blocks: int, rng: np.random.Generator) -> np.ndarray:
    """Répartition par échanges pour les plans sans construction algébrique simple."""
    labels, matrices = _centred_terms(coded)
    columns = []
    for (order, _), matrix in zip(labels, matrices):
        for column in matrix.T:
            norm = float(np.linalg.norm(column))
            if norm > 1e-9:
                # Les effets principaux priment sur les interactions et la courbure.
                columns.append(column / norm * (10.0 if order == 1 else 1.0))
    n = len(coded)
    base = np.arange(n) % blocks
    if not columns:
        return rng.permutation(base) + 1
    terms = np.column_stack(columns)
    gram = terms @ terms.T
    diagonal = np.diag(gram)
    sizes = np.bincount(base, minlength=blocks).astype(float)

    best, best_cost = base, np.inf
    for _ in range(12 if n <= 100 else 3):
        current = rng.permutation(base)
        for _ in range(4 * n):
            indicator = np.eye(blocks)[current]
            totals = gram @ indicator  # produit de chaque essai avec la somme de chaque bloc
            own = totals[np.arange(n), current]
            to_other = totals[:, current]  # [i, j] : essai i avec le bloc de j
            inverse = 1.0 / sizes[current]
            distance = diagonal[:, None] + diagonal[None, :] - 2 * gram
            # Variation du critère si les essais i et j échangent leurs blocs.
            delta = (2 * (to_other.T - own[:, None]) + distance) * inverse[:, None] + (
                2 * (to_other - own[None, :]) + distance
            ) * inverse[None, :]
            delta[current[:, None] == current[None, :]] = 0.0
            i, j = np.unravel_index(int(np.argmin(delta)), delta.shape)
            if delta[i, j] > -1e-9:
                break
            current[i], current[j] = current[j], current[i]
        indicator = np.eye(blocks)[current]
        cost = float(np.sum(np.einsum("ib,ij,jb->b", indicator, gram, indicator) / sizes))
        if cost < best_cost - 1e-9:
            best, best_cost = current.copy(), cost
        if best_cost < 1e-9:
            break
    return best + 1


def assign_blocks(
    coded: pd.DataFrame,
    blocks: int,
    rng: np.random.Generator,
    replicates: pd.Series | None = None,
) -> np.ndarray:
    """Attribue un bloc (1..blocks) à chaque ligne du plan, avant le tirage de l'ordre."""
    n = len(coded)
    if blocks <= 1:
        return np.ones(n, dtype=int)
    if n < 2 * blocks:
        raise ValueError(
            f"{blocks} blocs pour {n} essais : chaque bloc doit contenir au moins deux essais."
        )
    coded = coded.reset_index(drop=True)
    if replicates is not None:
        groups = np.asarray(replicates, dtype=int) - 1
        count = int(groups.max()) + 1
        if count % blocks == 0:
            # Chaque bloc reçoit des répétitions entières : aucun effet n'est confondu.
            return groups % blocks + 1
        parts = [_generator_blocks(coded[groups == group], blocks) for group in range(count)]
        if all(part is not None for part in parts):
            assignment = np.empty(n, dtype=int)
            for group, part in enumerate(parts):
                assignment[groups == group] = part
            return assignment
    generated = _generator_blocks(coded, blocks)
    return generated if generated is not None else _exchange_blocks(coded, blocks, rng)
