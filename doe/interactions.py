"""Quels facteurs interagissent ? Une réponse claire pour chaque paire."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations, product

import numpy as np
import pandas as pd
from patsy import dmatrix

from .modeling import DOEModelResult, Term, _term_formula, _term_p_values, apply_transform, fit_doe_model

CLEAR = "Interaction nette"
NOT_SEEN = "Pas d'interaction visible"
UNKNOWN = "Impossible à dire avec ce plan"


@dataclass(slots=True)
class InteractionPair:
    first: str
    second: str
    status: str
    p: float
    amplitude: float
    at_most: float
    crossing: bool
    message: str
    lines: pd.DataFrame | None


def _estimable_pairs(result: DOEModelResult, pairs: list[Term]) -> dict[Term, list[str]]:
    """Paires impossibles à isoler, avec les effets auxquels elles ressemblent le plus.

    Chaque paire est jugée face à tous les facteurs et à toutes les autres paires, même
    absentes du modèle : sinon un effet confondu passerait pour une conclusion.
    """
    categorical = set(result.categorical_factors)
    names = result.original_to_internal
    data = result.clean_internal
    singles = [(name,) for name in result.factors]
    squares = [term for term in result.terms if len(set(term)) < len(term)]
    blocks: dict[Term, np.ndarray] = {}
    for term in [*singles, *squares, *pairs]:
        if any(data[names[name]].nunique() < 2 for name in term):
            blocks[term] = np.zeros((len(data), 1))
            continue
        columns = np.asarray(dmatrix("0 + " + _term_formula(term, names, categorical), data))
        blocks[term] = columns - columns.mean(axis=0)
    extra = []
    if result.config.block_column and data["BlockFactor"].nunique() > 1:
        indicator = pd.get_dummies(data["BlockFactor"]).to_numpy(dtype=float)
        extra.append(indicator - indicator.mean(axis=0))
    for covariate in result.config.covariates:
        values = data[[names[covariate]]].to_numpy(dtype=float)
        extra.append(values - values.mean(axis=0))

    confounded: dict[Term, list[str]] = {}
    for pair in pairs:
        others = np.column_stack([*extra, *(value for term, value in blocks.items() if term != pair)])
        basis, singular, _ = np.linalg.svd(others, full_matrices=False)
        basis = basis[:, singular > 1e-8]
        own = blocks[pair]
        rest = own - basis @ (basis.T @ own)
        # Le nombre de colonnes utiles compte, car un facteur à k niveaux en apporte k - 1.
        expected = np.prod(
            [data[names[name]].nunique() - 1 if name in categorical else 1 for name in pair]
        )
        if np.linalg.matrix_rank(rest, tol=1e-6 * np.sqrt(len(own))) < expected:
            likeness = {
                " × ".join(term): _shared_part(own, value)
                for term, value in blocks.items()
                if term != pair and len(set(term)) == len(term)
            }
            closest = sorted(likeness, key=likeness.get, reverse=True)
            confounded[pair] = [name for name in closest if likeness[name] > 0.1][:3]
    return confounded


def _shared_part(own: np.ndarray, other: np.ndarray) -> float:
    total = float(np.sum(own**2))
    basis, singular, _ = np.linalg.svd(other, full_matrices=False)
    basis = basis[:, singular > 1e-8]
    return float(np.sum((basis.T @ own) ** 2)) / total if total > 1e-12 else 0.0


def mains_mixed_with_pairs(result: DOEModelResult) -> bool:
    """Vrai si une interaction absente du modèle peut se faire passer pour l'effet d'un facteur seul."""
    categorical = set(result.categorical_factors)
    names, data = result.original_to_internal, result.clean_internal

    def columns(term: Term) -> np.ndarray:
        values = np.asarray(dmatrix("0 + " + _term_formula(term, names, categorical), data))
        return values - values.mean(axis=0)

    varied = [factor for factor in result.factors if data[names[factor]].nunique() > 1]
    return any(
        _shared_part(columns((factor,)), columns(pair)) > 0.05
        for pair in combinations(varied, 2)
        # Une paire déjà dans le modèle a son propre terme : elle ne fausse plus les facteurs seuls.
        if pair not in result.terms
        for factor in varied
        if factor not in pair and (factor,) in result.terms
    )


def _with_pair(result: DOEModelResult, pair: Term) -> DOEModelResult:
    """Remet la paire et ses deux facteurs dans le modèle quand elle en a été retirée."""
    if pair in result.terms:
        return result
    wanted = [*result.terms, *((name,) for name in pair if (name,) not in result.terms), pair]
    return fit_doe_model(
        result.clean_original,
        response=result.response,
        factors=result.factors,
        categorical_factors=result.categorical_factors,
        config=replace(result.config, terms=wanted),
        model_units=result.model_units,
        factor_metadata=result.factor_metadata,
    )


def _levels(result: DOEModelResult, factor: str) -> list:
    if factor in result.categorical_factors:
        return sorted(result.clean_original[factor].unique().tolist(), key=str)
    low, high = result.physical_domain(factor)
    return [float(low), float(high)]


def _adjusted_means(result: DOEModelResult, pair: Term) -> pd.DataFrame:
    """Réponse prévue pour chaque combinaison, les autres facteurs restant au milieu."""
    first, second = pair
    levels = {first: _levels(result, first), second: _levels(result, second)}
    if (first, first) in result.terms:
        low, high = levels[first]
        levels[first] = np.linspace(low, high, 9).tolist()
    grid = {}
    for factor in result.factors:
        values = levels.get(factor, _levels(result, factor))
        if factor not in pair and factor in result.quantitative_factors:
            values = [sum(values) / 2]
        grid[factor] = values
    frame = pd.DataFrame(list(product(*grid.values())), columns=list(grid))
    frame["Prevision"] = result.predict_physical(frame)["mean"].to_numpy()
    return frame.groupby([first, second], sort=False, as_index=False)["Prevision"].mean()


def _interaction_part(lines: pd.DataFrame, pair: Term) -> np.ndarray:
    table = lines.pivot(index=pair[0], columns=pair[1], values="Prevision").to_numpy()
    table = table[[0, -1]] if len(table) == 9 else table
    return table - table.mean(axis=0) - table.mean(axis=1, keepdims=True) + table.mean()


def _reversal(result: DOEModelResult, lines: pd.DataFrame, pair: Term) -> tuple[bool, bool]:
    """L'ordre de deux droites change-t-il, et assez pour changer le choix d'un réglage ?

    Des courbes presque confondues se croisent souvent. L'écart doit dépasser, des deux côtés, 5 % de
    l'étendue du graphique et, en simulation, l'erreur habituelle du modèle.
    """
    table = lines.pivot(index=pair[0], columns=pair[1], values="Prevision").to_numpy()
    scales = [(table, 0.05 * np.ptp(table))]
    error = result.fit_statistics["Erreur_modele"]
    if result.config.deterministic and np.isfinite(error):
        scales.append((apply_transform(table, result.transform), 2 * error))
    crossed, clear = False, False
    for i, j in combinations(range(table.shape[1]), 2):
        gaps = [(values[:, i] - values[:, j], least) for values, least in scales]
        crossed |= bool(gaps[0][0].min() < 0 < gaps[0][0].max())
        clear |= all(gap.min() < -least and gap.max() > least for gap, least in gaps)
    return crossed, clear


def _upper_bound(result: DOEModelResult, pair: Term, amplitude: float) -> float:
    """Plus grande interaction encore compatible avec les mesures."""
    rows = result.coefficients[result.coefficients["Terme"] == ":".join(pair)]
    if len(rows) != 1:
        return np.nan
    row = rows.iloc[0]
    low, high = (row[name] for name in result.coefficients if name.startswith("IC_"))
    if not np.isfinite(low) or abs(row["Coefficient"]) < 1e-12:
        return np.nan
    return amplitude * max(abs(low), abs(high)) / abs(row["Coefficient"])


def _decide(result: DOEModelResult, pair: Term, amplitude: float) -> tuple[bool | None, float]:
    """Indique si l'interaction se voit, ou ``None`` si rien ne permet d'en juger."""
    if result.config.deterministic:
        error = result.fit_statistics["Erreur_prevision"]
        # Sans erreur de mesure, on compare l'interaction à l'erreur du modèle lui-même.
        return (amplitude > 2 * error if np.isfinite(error) else None), np.nan
    if result.lenth is not None:
        return result.lenth.is_significant(":".join(pair)), np.nan
    if not result.fit_statistics["Tests_valides"]:
        return None, np.nan
    p = _term_p_values(result)[pair]
    return (p <= result.config.alpha if np.isfinite(p) else None), p


def analyze_interactions(result: DOEModelResult) -> list[InteractionPair]:
    """Classe chaque paire de facteurs : nette, non visible, ou impossible à dire."""
    if result.config.mixture_factors:
        raise ValueError("Dans un mélange, les composants se lisent sur le diagramme de mélange.")
    pairs: list[Term] = list(combinations(result.factors, 2))
    confounded = _estimable_pairs(result, pairs)
    linear = result.transform in (None, 1)
    answers = []
    for pair in pairs:
        title = f"{pair[0]} et {pair[1]}"
        if pair in confounded:
            similar = confounded[pair]
            message = f"{title} : ce plan ne permet pas de savoir si ces deux facteurs interagissent"
            message += f", car l'effet se mélange avec {', '.join(similar)}." if similar else "."
            answers.append(
                InteractionPair(*pair, UNKNOWN, np.nan, np.nan, np.nan, False, message, None)
            )
            continue
        model = _with_pair(result, pair)
        lines = _adjusted_means(model, pair)
        amplitude = float(2 * np.abs(_interaction_part(lines, pair)).max())
        visible, p = _decide(model, pair, amplitude)
        at_most = _upper_bound(model, pair, amplitude) if linear else np.nan
        crossed, crossing = _reversal(model, lines, pair)
        if visible is None:
            status = UNKNOWN
            message = (
                f"{title} : il manque des essais répétés pour savoir si ces deux facteurs interagissent."
            )
            lines = None
        elif visible:
            status = CLEAR
            message = f"{title} interagissent : l'effet de l'un dépend du réglage de l'autre."
            message += (
                " Les droites se croisent : le meilleur réglage de l'un change selon l'autre."
                if crossing
                else " Des droites se croisent, mais leur écart est trop petit pour changer le choix du réglage."
                if crossed
                else " Les droites ne sont pas parallèles, mais ne se croisent pas dans la plage étudiée."
            )
        else:
            status = NOT_SEEN
            message = f"{title} : aucune interaction visible entre ces deux facteurs."
        answers.append(
            InteractionPair(
                *pair,
                status,
                p,
                amplitude if linear else np.nan,
                at_most if status == NOT_SEEN else np.nan,
                crossing and status == CLEAR,
                message,
                lines,
            )
        )
    return answers


def interaction_table(answers: list[InteractionPair]) -> pd.DataFrame:
    """Résumé sous forme de tableau, pour l'écran et le rapport."""
    return pd.DataFrame(
        {
            "Facteurs": [f"{answer.first} × {answer.second}" for answer in answers],
            "Conclusion": [answer.status for answer in answers],
            "Ampleur": [answer.amplitude for answer in answers],
            "Au_plus": [answer.at_most for answer in answers],
            "Droites_croisees": [answer.crossing for answer in answers],
            "p": [answer.p for answer in answers],
        }
    )
