"""Plans pour facteurs difficiles à changer (parcelles divisées)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from patsy import dmatrix

from .designs import DesignResult, FactorSpec
from .mixed import fit_with_variances
from .modeling import AnalysisConfig, _normalize_terms, _standard_terms, _term_formula
from .power import detectable_ratio

_SURFACE = {"ccd", "box_behnken"}
_EXCLUDED = {"mixture"}


def split_plot_design(
    result: DesignResult,
    factors: list[FactorSpec],
    *,
    replicates: int = 2,
    randomize: bool = True,
    seed: int = 2026,
    blocks: int = 1,
    center_plots: int = 0,
) -> DesignResult:
    """Regroupe les essais pour ne changer les facteurs difficiles qu'entre deux groupes.

    Chaque groupe (colonne ``WholePlot``) correspond à un vrai réglage des facteurs
    difficiles : il faut refaire ce réglage même si deux groupes voisins ont le même.

    ``blocks`` répartit les répétitions entières, par exemple une par jour. ``center_plots``
    ajoute des groupes au centre de toutes les plages : dans une surface de réponse, ils
    mesurent l'erreur de réglage sans répéter tout le plan.
    """
    hard = [factor.name for factor in factors if factor.hard_to_change]
    if not hard:
        raise ValueError("Indiquez au moins un facteur difficile à changer.")
    if len(hard) == len(factors):
        raise ValueError(
            "Gardez au moins un facteur facile à changer dans le plan. Si tous sont difficiles, "
            "décochez l'option et refaites tous les réglages à chaque essai."
        )
    plan_type = result.metadata.get("plan_type")
    if plan_type in _EXCLUDED:
        raise ValueError("Un plan de mélange n'accepte pas encore de facteur difficile à changer.")
    if center_plots and (
        plan_type not in _SURFACE or any(factor.kind == "categorical" for factor in factors)
    ):
        raise ValueError("Les groupes au centre sont réservés aux plans composites et Box-Behnken.")
    if replicates < 2 and not center_plots:
        raise ValueError(
            "Chaque réglage difficile doit être refait au moins deux fois pour pouvoir conclure."
        )
    blocks = max(1, int(blocks))
    if replicates % blocks:
        raise ValueError(
            f"Avec un facteur difficile à changer, chaque bloc reçoit des répétitions entières : "
            f"{replicates} répétitions ne se partagent pas en {blocks} blocs."
        )

    names = [factor.name for factor in factors]
    coded = result.coded_design.sort_values("StdOrder")[names].reset_index(drop=True)
    physical = result.design.sort_values("StdOrder")[names].reset_index(drop=True)
    plots = _plots(coded, hard, pad=plan_type in _SURFACE)
    if center_plots:
        center = np.flatnonzero((coded == 0).all(axis=1))
        size = min(len(rows) for rows in plots)
        # Les essais au centre du plan de départ sont remplacés par ces groupes.
        plots = [
            np.setdiff1d(rows, center) if len(np.setdiff1d(rows, center)) > 1 else rows
            for rows in plots
        ]
        plots += [np.full(size, center[0])] * center_plots
    if min(len(rows) for rows in plots) < 2:
        raise ValueError(
            "Ce plan change les facteurs difficiles presque à chaque essai : il n'y a rien à "
            "regrouper. Choisissez un plan factoriel, ou gardez un seul facteur difficile."
        )

    used = np.concatenate([rows for rows in plots])
    distinct = coded.loc[used, hard].drop_duplicates()
    settings = len(distinct)
    if plan_type in _SURFACE:
        # Une surface de réponse estime les facteurs difficiles avec un modèle du second degré.
        settings = min(settings, 1 + 2 * len(hard) + len(hard) * (len(hard) - 1) // 2)
    freedom = len(plots) * replicates - settings - (blocks - 1)
    if freedom < 2:
        raise ValueError(
            "Il ne reste pas assez de groupes pour mesurer l'erreur des réglages difficiles. "
            "Ajoutez une répétition ou retirez les blocs."
        )

    rng = np.random.default_rng(seed)
    order: list[int] = []
    standard: list[int] = []
    replicate_values: list[int] = []
    plot_values: list[int] = []
    starts = np.cumsum([0, *(len(rows) for rows in plots)])
    for replicate in range(replicates):
        # Chaque répétition contient une fois chaque groupe, dans un ordre tiré au sort.
        for position, plot in enumerate(
            rng.permutation(len(plots)) if randomize else range(len(plots))
        ):
            rows = plots[plot]
            within = rng.permutation(len(rows)) if randomize else np.arange(len(rows))
            order.extend(rows[within])
            standard.extend(replicate * starts[-1] + starts[plot] + within + 1)
            replicate_values.extend([replicate + 1] * len(rows))
            plot_values.extend([replicate * len(plots) + position + 1] * len(rows))

    block_values = (np.array(replicate_values) - 1) // (replicates // blocks) + 1
    frames = []
    for frame in (physical, coded):
        arranged = frame.iloc[order].reset_index(drop=True)
        arranged.insert(0, "StdOrder", standard)
        arranged.insert(1, "RunOrder", np.arange(1, len(arranged) + 1))
        arranged.insert(2, "Block", block_values)
        arranged.insert(3, "WholePlot", plot_values)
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
            "whole_plots": len(plots) * replicates,
            "replicates": replicates,
            "blocks": blocks,
            "runs": len(order),
            "center_points": int((frames[1][names] == 0).all(axis=1).sum())
            if result.metadata.get("center_points")
            else 0,
            "randomized": randomize,
            "seed": seed,
        },
    )


def split_plot_repeats(result: DesignResult, factors: list[FactorSpec], wanted: int) -> dict[str, int]:
    """Répétitions à demander pour pouvoir conclure sur les facteurs difficiles.

    Avec plusieurs facteurs difficiles, trois groupes au centre coûtent moins d'essais que de
    refaire toute une surface de réponse (Vining, Kowalski et Montgomery, 2005).
    """
    hard = sum(factor.hard_to_change for factor in factors)
    if result.metadata.get("plan_type") in _SURFACE and hard >= 2 and wanted < 2:
        return {"replicates": 1, "center_plots": 3}
    return {"replicates": max(2, wanted), "center_plots": 0}


def _plots(coded: pd.DataFrame, hard: list[str], *, pad: bool) -> list[np.ndarray]:
    """Lignes du plan réunies par réglage des facteurs difficiles."""
    groups = coded.groupby(hard, sort=False).ngroup().to_numpy()
    plots = [np.flatnonzero(groups == group) for group in range(groups.max() + 1)]
    larger = [len(rows) for rows in plots if len(rows) > 1]
    if pad and larger:
        # Un réglage difficile coûte cher : autant y faire plusieurs essais plutôt qu'un seul.
        size = min(larger)
        plots = [np.resize(rows, max(size, len(rows))) for rows in plots]
    return plots


def split_plot_detectable(
    design: DesignResult,
    factors: list[FactorSpec],
    config: AnalysisConfig,
    *,
    plot_ratio: float = 1.0,
) -> dict[str, float]:
    """Plus petit effet visible de chaque facteur quantitatif, en écarts-types d'un essai.

    ``plot_ratio`` compare la variance ajoutée par un nouveau réglage difficile à celle d'un
    essai. Elle est inconnue avant l'étude : on les suppose égales.
    """
    names = {factor.name: f"X{index + 1}" for index, factor in enumerate(factors)}
    categorical = {factor.name for factor in factors if factor.kind == "categorical"}
    data = design.coded_design.rename(columns=names)
    terms = _normalize_terms(
        config.terms
        if config.terms is not None
        else _standard_terms(list(names), set(names) - categorical, config),
        list(names),
        categorical,
    )
    pieces = [_term_formula(term, names, categorical) for term in terms]
    if data["Block"].nunique() > 1:
        pieces.append("C(Block, Sum)")
    exog = np.empty((len(data), 0))
    positions: dict[str, int] = {}
    for text in ["1", *pieces]:
        columns = np.asarray(dmatrix(text if text == "1" else f"0 + {text}", data))
        candidate = np.column_stack([exog, columns])
        if np.linalg.matrix_rank(candidate) < candidate.shape[1]:
            if "C(" not in text:
                continue
            # Un facteur catégoriel seul redonne la constante : on lui retire une colonne.
            columns = np.asarray(dmatrix(text, data))[:, 1:]
            candidate = np.column_stack([exog, columns])
            if np.linalg.matrix_rank(candidate) < candidate.shape[1]:
                continue
        positions[text] = exog.shape[1]
        exog = candidate
    indicator = pd.get_dummies(data["WholePlot"]).to_numpy(dtype=float)
    if np.linalg.matrix_rank(np.column_stack([exog, indicator])) >= len(exog):
        return {}
    fitted = fit_with_variances(exog, np.zeros(len(exog)), indicator, plot_ratio, 1.0)
    ratios = {}
    for name in names:
        column = positions.get(names[name])
        if name in categorical or column is None:
            continue
        variance, degrees = fitted.variance(np.eye(exog.shape[1])[column])
        if degrees[0] >= 1 - 1e-6:
            ratios[name] = detectable_ratio(1 / float(variance[0]), float(degrees[0]))
    return ratios


def setting_changes(design: pd.DataFrame, factor: str) -> int:
    """Nombre de fois où un facteur change de valeur en suivant l'ordre des essais."""
    values = design.sort_values("RunOrder")[factor].to_numpy()
    return int(np.sum(values[1:] != values[:-1]))
