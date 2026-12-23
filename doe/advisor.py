"""Conseil : quel plan choisir quand on n'est pas spécialiste.

L'utilisateur répond à quelques questions. Le logiciel propose un plan, dit pourquoi, et montre
une ou deux autres possibilités. Un plan proposé est toujours déjà construit, donc réalisable.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from math import prod
from typing import Literal

import numpy as np

from .designs import (
    DesignResult,
    FactorSpec,
    box_behnken_design,
    central_composite_design,
    full_factorial,
    replicate_design,
    taguchi_design,
)
from .mixture import mixture_bounds, mixture_design
from .modeling import AnalysisConfig, fit_doe_model
from .optimal import LinearConstraint, d_optimal_design
from .power import detectable_ratio
from .screening import definitive_screening, fractional_factorial, plackett_burman
from .splitplot import split_plot_design, split_plot_detectable, split_plot_repeats

Goal = Literal["comprendre", "regler", "robustesse", "formule"]

# En dessous, le modèle ne peut pas être calculé.
SMALLEST_ANALYSIS = 4

GOAL_QUESTIONS: dict[str, str] = {
    "comprendre": "Savoir quels réglages comptent vraiment",
    "regler": "Trouver le meilleur réglage",
    "robustesse": "Obtenir un résultat stable malgré les perturbations",
    "formule": "Doser les composants d'un mélange",
}


@dataclass(slots=True)
class StudyNeeds:
    """Réponses de l'utilisateur aux questions du logiciel."""

    goal: Goal = "comprendre"
    maximum_runs: int | None = None
    extremes_risky: bool = False
    simulation: bool = False
    smallest_effect: float | None = None
    usual_variation: float | None = None
    constraints: list[LinearConstraint] = field(default_factory=list)
    forbidden: list[dict[str, object]] = field(default_factory=list)


@dataclass(slots=True)
class PlanOption:
    title: str
    design: DesignResult
    config: AnalysisConfig
    reason: str
    learns: list[str]
    limits: list[str]
    detectable: float
    # Même mesure pour les facteurs difficiles à changer, vus avec moins de précision.
    detectable_hard: float = float("nan")

    @property
    def runs(self) -> int:
        return len(self.design.design)


@dataclass(slots=True)
class PlanAdvice:
    best: PlanOption
    alternatives: list[tuple[str, PlanOption]]
    notes: list[str]


@dataclass(slots=True)
class _Candidate:
    title: str
    build: Callable[[int], DesignResult]
    reason: str
    learns: list[str]
    limits: list[str]
    replicates: int = 1
    can_repeat: bool = True
    interactions: bool = True
    quadratic: bool = False


_MAINS = "l'effet de chaque réglage"
_PAIRS = "les interactions entre deux réglages"
_CURVE = "la courbure, donc un optimum à l'intérieur des plages"
_CENTER_ALERT = "une alerte si la réponse est courbe, grâce aux essais au centre"


def _grouped(base: DesignResult, factors: list[FactorSpec], count: int) -> DesignResult:
    """Regroupe les essais par réglage difficile, avec assez de groupes pour conclure."""
    return split_plot_design(base, factors, **split_plot_repeats(base, factors, count))


def _two_level_candidates(
    factors: list[FactorSpec], numeric: bool, needs: StudyNeeds
) -> list[_Candidate]:
    """Du plan le plus instructif au plus économique, pour des facteurs à deux niveaux."""
    k = len(factors)
    centers = 0 if not numeric else (1 if needs.simulation else 3)
    alert = [_CENTER_ALERT] if centers else []
    hard = any(factor.hard_to_change for factor in factors)
    candidates: list[_Candidate] = []

    def full(replicates: int, middle: int, reason: str) -> _Candidate:
        def build(count: int) -> DesignResult:
            if hard:
                return _grouped(full_factorial(factors), factors, count)
            return replicate_design(full_factorial(factors, center_points=middle), count)

        return _Candidate(
            "Plan factoriel complet",
            build,
            reason,
            [_MAINS, _PAIRS, *([_CENTER_ALERT] if middle and not hard else [])],
            [],
            1 if needs.simulation else replicates,
        )

    def fraction(runs: int, separates_pairs: bool) -> _Candidate:
        def build(count: int) -> DesignResult:
            if hard:
                return _grouped(fractional_factorial(factors, runs=runs), factors, count)
            return replicate_design(
                fractional_factorial(factors, runs=runs, center_points=centers), count
            )

        if separates_pairs:
            return _Candidate(
                "Plan fractionnaire détaillé",
                build,
                f"Une partie bien choisie des {2**k} combinaisons suffit pour séparer les effets "
                "et les interactions doubles.",
                [_MAINS, _PAIRS, *([] if hard else alert)],
                [],
            )
        return _Candidate(
            "Plan fractionnaire économique",
            build,
            f"Avec {k} facteurs, il faut d'abord repérer ceux qui comptent. Ici, une interaction "
            "double ne peut pas fausser l'effet d'un réglage.",
            [_MAINS, *([] if hard else alert)],
            ["Les interactions sont mélangées entre elles : un second plan, plus petit, les précisera."],
        )

    if k <= 4:
        copies = {1: 4, 2: 3, 3: 2, 4: 1}[k]
        reason = "Toutes les combinaisons sont essayées : c'est le plan le plus simple à lire."
        if k == 2 and needs.simulation and numeric:
            candidates.append(_optimal_candidate(factors, needs, interactions=True, quadratic=False, reason=_BETWEEN))
        candidates.append(full(copies, centers if k == 4 else 0, reason))
        if k == 3 and centers:
            candidates.append(full(1, centers, reason + " Les essais au centre remplacent la répétition."))
        if k == 2:
            candidates.append(full(2, 0, reason))
        if k == 4:
            candidates.append(fraction(8, False))
    else:
        detailed = {5: 16, 6: 32, 7: 64, 8: 64}.get(k)
        economic = {5: 0, 6: 16, 7: 16, 8: 16}.get(k, 32 if k <= 16 else 64)
        if economic:
            candidates.append(fraction(economic, False))
        if detailed:
            candidates.append(fraction(detailed, True))
        if numeric and not hard and k <= 12:
            candidates.append(
                _Candidate(
                    "Criblage définitif",
                    lambda _: definitive_screening(factors, center_points=1),
                    "Trois niveaux par réglage, avec peu d'essais : l'effet de chaque réglage n'est "
                    "faussé ni par les interactions, ni par la courbure.",
                    [_MAINS, "une première idée des courbures"],
                    ["Les interactions et les courbures ne sont sûres que si peu de réglages comptent."],
                    can_repeat=False,
                    interactions=False,
                )
            )
    if 5 <= k <= 47 and not hard:
        candidates.append(
            _Candidate(
                "Plackett-Burman",
                lambda count: replicate_design(plackett_burman(factors, center_points=centers), count),
                f"C'est le tri le plus économique pour {k} facteurs.",
                [_MAINS, *alert],
                [
                    "Ce plan suppose que les facteurs n'interagissent pas. Une forte interaction peut "
                    "faire croire à un effet qui n'existe pas."
                ],
                interactions=False,
            )
        )
    return candidates


# Simulation où les extrêmes seuls donneraient autant de calculs que d'inconnues.
_BETWEEN = "Des valeurs intermédiaires s'ajoutent aux extrêmes, pour pouvoir vérifier le modèle."


def _optimal_candidate(
    factors: list[FactorSpec], needs: StudyNeeds, *, interactions: bool, quadratic: bool, reason: str
) -> _Candidate:
    config = AnalysisConfig(include_interactions=interactions, include_quadratic=quadratic)

    def build(_: int) -> DesignResult:
        columns = _model_size(factors, interactions, quadratic)
        return d_optimal_design(
            factors,
            columns + max(4, round(0.3 * columns)),
            config=config,
            constraints=needs.constraints,
            forbidden=needs.forbidden,
            repeats=not needs.simulation,
            checkable=True,
        )

    return _Candidate(
        "Plan sur mesure (D-optimal)",
        build,
        reason,
        [_MAINS, *([_PAIRS] if interactions else []), *([_CURVE] if quadratic else [])],
        [
            "Le plan est calculé pour un modèle précis : une fois lancé, il ne permet guère de "
            "changer de question.",
            *([] if interactions else ["Il suppose que les facteurs n'interagissent pas."]),
        ],
        can_repeat=False,
        interactions=interactions,
        quadratic=quadratic,
    )


def _model_size(factors: list[FactorSpec], interactions: bool, quadratic: bool) -> int:
    sizes = [
        len(factor.physical_levels()) - 1 if factor.kind == "categorical" else 1 for factor in factors
    ]
    total = 1 + sum(sizes)
    if interactions:
        total += (sum(sizes) ** 2 - sum(size**2 for size in sizes)) // 2
    if quadratic:
        total += sum(factor.kind != "categorical" for factor in factors)
    return total


def _surface_candidates(
    factors: list[FactorSpec], numeric: bool, needs: StudyNeeds
) -> list[_Candidate]:
    k = len(factors)
    learns = [_MAINS, *([_PAIRS] if k > 1 else []), _CURVE]
    middle = 1 if needs.simulation else None
    hard = any(factor.hard_to_change for factor in factors)

    def arrange(base: DesignResult, count: int) -> DesignResult:
        return _grouped(base, factors, count) if hard else base

    custom = _optimal_candidate(
        factors,
        needs,
        interactions=k > 1,
        quadratic=True,
        reason=(
            "Les plans classiques de recherche d'optimum ne conviennent pas à ces facteurs. "
            "Le logiciel choisit les essais les plus instructifs."
            if k == 1 or not numeric
            else "Il cherche un optimum avec moins d'essais que les plans classiques."
        ),
    )
    if not numeric or k == 1:
        return [custom]
    composite = _Candidate(
        "Plan composite centré",
        lambda count: arrange(
            central_composite_design(
                factors, center_points=middle or (3 if hard else 6 if k == 3 else 5)
            ),
            count,
        ),
        "Il teste les extrêmes, le milieu et le centre de chaque plage, sans jamais en sortir : "
        "c'est ce qu'il faut pour trouver un optimum.",
        learns,
        [],
        can_repeat=False,
        quadratic=True,
    )
    if hard:
        composite.can_repeat = True
    if k == 2:
        return [composite]
    box = _Candidate(
        "Box-Behnken",
        lambda count: arrange(box_behnken_design(factors, center_points=middle or 3), count),
        "Il cherche un optimum sans jamais pousser tous les réglages à l'extrême en même temps.",
        learns,
        ["Il prévoit moins bien dans les coins, où plusieurs réglages sont à l'extrême."],
        can_repeat=False,
        quadratic=True,
    )
    if hard:
        box.can_repeat = True
        return [box, composite] if needs.extremes_risky else [composite, box]
    return [box, composite, custom] if needs.extremes_risky else [composite, box, custom]


def _sweep(factor: FactorSpec) -> _Candidate:
    """Un seul réglage, sans hasard : des calculs régulièrement espacés suffisent à tracer la courbe."""
    levels = list(factor.levels) if len(factor.levels) >= 5 else np.linspace(factor.low, factor.high, 5).tolist()
    return _Candidate(
        "Balayage régulier",
        lambda count: full_factorial([replace(factor, levels=levels)]),
        "Avec un seul réglage et un calcul sans hasard, des points réguliers suffisent à tracer la courbe.",
        [_MAINS, _CURVE],
        [],
        can_repeat=False,
        interactions=False,
        quadratic=True,
    )


def _robust_candidates(factors: list[FactorSpec]) -> list[_Candidate]:
    counts = [len(factor.physical_levels()) for factor in factors]
    names = (
        ["L4", "L8", "L16"] if max(counts) == 2 else ["L9", "L18", "L27"] if max(counts) == 3 else []
    )
    capacity = {"L4": 3, "L8": 7, "L16": 15, "L9": 4, "L18": 7, "L27": 13}
    fitting = [name for name in names if capacity[name] >= len(factors)]
    limits = [
        "Chaque réglage est essayé plusieurs fois : faites ces essais dans des conditions différentes "
        "(lot de matière, jour, machine), sinon la stabilité n'est pas mesurée.",
        "Ce plan suppose que les facteurs n'interagissent pas.",
    ]
    return [
        _Candidate(
            f"Taguchi {name}",
            lambda count, name=name: replicate_design(taguchi_design(factors, name), count),
            "Chaque réglage est essayé dans plusieurs conditions, pour garder celui qui varie le moins.",
            [_MAINS, "la stabilité de chaque réglage"],
            limits,
            # Avec quatre réglages seulement, deux passages ne suffisent pas à voir un effet.
            replicates=4 if name == "L4" else 2,
            interactions=False,
        )
        for name in fitting[:2]
    ]


def _mixture_candidates(factors: list[FactorSpec], needs: StudyNeeds) -> list[_Candidate]:
    low, high = mixture_bounds(factors)
    tight = bool(np.any(high < low + (1 - low.sum()) - 1e-9))
    learns = ["l'effet de chaque composant", "les mélanges qui agissent mieux ensemble que séparément"]
    kinds = [("vertices", "Mélange par sommets")] if tight else [
        ("lattice", "Réseau de mélanges"),
        ("centroid", "Mélanges centrés"),
    ]
    return [
        _Candidate(
            title,
            lambda count, kind=kind: mixture_design(factors, kind=kind, replicates=count),
            "La somme des proportions reste fixe : il faut un plan prévu pour les mélanges.",
            learns,
            [],
            replicates=1 if needs.simulation or len(factors) > 3 else 2,
        )
        for kind, title in kinds
    ]


def _detectable(
    design: DesignResult, factors: list[FactorSpec], config: AnalysisConfig
) -> tuple[float, float]:
    """Plus petit effet visible, en multiples de la variation normale des mesures.

    La seconde valeur concerne les facteurs difficiles à changer, s'il y en a.
    """
    missing = float("nan")
    if design.metadata.get("split_plot"):
        ratios = split_plot_detectable(design, factors, config)
        hard = set(design.metadata["hard_factors"])
        return (
            max((ratio for name, ratio in ratios.items() if name not in hard), default=missing),
            max((ratio for name, ratio in ratios.items() if name in hard), default=missing),
        )
    return _single_error_detectable(design, factors, config), missing


def _single_error_detectable(
    design: DesignResult, factors: list[FactorSpec], config: AnalysisConfig
) -> float:
    if config.mixture_factors:
        return float("nan")
    names = [factor.name for factor in factors]
    categorical = [factor.name for factor in factors if factor.kind == "categorical"]
    data = design.coded_design[names].copy()
    data["_reponse"] = np.random.default_rng(0).normal(size=len(data))
    fitted = fit_doe_model(
        data,
        response="_reponse",
        factors=names,
        categorical_factors=categorical,
        config=config,
        model_units="coded",
    )
    degrees = int(fitted.fit_statistics["DDL_residuels"])
    if degrees < 1:
        return float("nan")
    position = [fitted.coefficients["Terme"].tolist().index(name) for name in names if name not in categorical]
    if not position:
        return float("nan")
    worst = float(np.max(np.diag(fitted.covariance_sub)[position]))
    return detectable_ratio(1 / worst, degrees)


def _make(
    candidate: _Candidate, factors: list[FactorSpec], needs: StudyNeeds, budget: float
) -> PlanOption | None:
    config = AnalysisConfig(
        include_interactions=candidate.interactions,
        include_quadratic=candidate.quadratic,
        mixture_factors=[factor.name for factor in factors] if needs.goal == "formule" else [],
        deterministic=needs.simulation,
    )

    def build(count: int) -> tuple[DesignResult, tuple[float, float]] | None:
        try:
            design = candidate.build(count)
        except ValueError:
            # Ce plan n'existe pas pour ces facteurs : le suivant prend sa place.
            return None
        if needs.simulation:
            return design, (float("nan"), float("nan"))
        return design, _detectable(design, factors, config)

    made = build(candidate.replicates)
    if made is None:
        return None
    if made[0].metadata.get("split_plot") and made[0].metadata["replicates"] == 2:
        # Avec deux passages seulement, un réglage difficile ne montre que de très gros effets.
        larger = build(3)
        if larger is not None and len(larger[0].design) <= min(budget, 24):
            made = larger
    if (
        needs.smallest_effect
        and needs.usual_variation
        and candidate.can_repeat
        and not needs.simulation
    ):
        wanted = abs(needs.smallest_effect) / needs.usual_variation
        first = max(candidate.replicates, made[0].metadata.get("replicates", 1)) + 1
        for count in range(first, 11):
            if not max(ratio if np.isfinite(ratio) else 0.0 for ratio in made[1]) > wanted:
                break
            larger = build(count)
            if larger is None or len(larger[0].design) > min(budget, 200):
                break
            made = larger
    design, detectable = made
    if design.metadata.get("split_plot"):
        config.hard_factors = design.metadata["hard_factors"]
        config.whole_plot_column = "WholePlot"
    # L'analyse reprend le modèle pour lequel le plan a été choisi.
    design.metadata["model"] = {
        "include_interactions": candidate.interactions,
        "include_quadratic": candidate.quadratic,
    }
    return PlanOption(
        candidate.title,
        design,
        config,
        candidate.reason,
        candidate.learns,
        list(candidate.limits),
        *detectable,
    )


def advise_plan(factors: list[FactorSpec], needs: StudyNeeds | None = None) -> PlanAdvice:
    """Propose un plan adapté aux réponses de l'utilisateur, avec une ou deux alternatives."""
    needs = needs or StudyNeeds()
    if not factors:
        raise ValueError("Définissez au moins un facteur.")
    if not needs.simulation and all(factor.hard_to_change for factor in factors):
        raise ValueError(
            "Tous vos facteurs sont difficiles à changer : il n'y a rien à regrouper. Décochez l'option "
            "et refaites tous les réglages à chaque essai."
        )
    ignored_hard = needs.simulation and any(factor.hard_to_change for factor in factors)
    if ignored_hard:
        factors = [replace(factor, hard_to_change=False) for factor in factors]
    k = len(factors)
    numeric = all(factor.kind != "categorical" and len(factor.levels) in (0, 2) for factor in factors)
    two_level = all(len(factor.physical_levels()) == 2 for factor in factors)
    hard = any(factor.hard_to_change for factor in factors)
    restricted = bool(needs.constraints or needs.forbidden)
    notes: list[str] = []
    if ignored_hard:
        notes.append(
            "Dans une simulation, aucun réglage n'est difficile à changer : les calculs ne sont pas regroupés."
        )
    goal = needs.goal

    if needs.simulation and k == 1 and goal != "formule":
        if factors[0].kind == "categorical":
            raise ValueError(
                "Avec un seul réglage et quelques choix, un plan n'apporte rien : lancez un calcul par choix "
                "et comparez les résultats."
            )
        candidates = [_sweep(factors[0])]
        goal = "regler"
    elif goal == "formule":
        candidates = _mixture_candidates(factors, needs)
    elif goal == "robustesse" and not needs.simulation:
        candidates = _robust_candidates(factors)
        if hard or restricted:
            raise ValueError(
                "Une étude de robustesse n'accepte ni facteur difficile à changer, ni combinaison interdite."
            )
    else:
        if goal == "robustesse":
            notes.append(
                "Une simulation donne toujours le même résultat : elle ne mesure pas la stabilité. "
                "Le plan proposé montre seulement quels réglages comptent."
            )
            goal = "comprendre"
        too_many = 5 if numeric else 4
        if goal == "regler" and k > too_many:
            notes.append(
                f"Avec {k} facteurs, procédez en deux temps : ce premier plan repère les réglages qui "
                "comptent, puis un second cherche le meilleur réglage sur ceux-là seulement."
            )
            goal = "comprendre"
        if goal == "regler" and not any(factor.kind != "categorical" for factor in factors):
            goal = "comprendre"
        if goal == "regler" and hard and not (numeric and k > 1):
            notes.append(
                "Avec un réglage difficile à changer et des facteurs en catégories ou à plusieurs "
                "niveaux, commencez par ce plan : il indique la bonne direction. La recherche précise "
                "d'un optimum viendra ensuite."
            )
            goal = "comprendre"
        if restricted:
            if hard:
                raise ValueError(
                    "Les combinaisons interdites et les facteurs difficiles à changer ne peuvent pas "
                    "encore être traités ensemble."
                )
            reason = "Certaines combinaisons sont impossibles : le plan est calculé pour les éviter."
            candidates = [
                _optimal_candidate(
                    factors, needs, interactions=True, quadratic=goal == "regler" and _any_numeric(factors),
                    reason=reason,
                ),
                _optimal_candidate(factors, needs, interactions=False, quadratic=False, reason=reason),
            ]
        elif goal == "regler":
            candidates = _surface_candidates(factors, numeric, needs)
            if two_level:
                candidates += _two_level_candidates(factors, numeric, needs)
        elif two_level:
            candidates = _two_level_candidates(factors, numeric, needs)
        else:
            candidates = _several_level_candidates(factors, needs)

    budget = needs.maximum_runs or float("inf")
    made = [option for c in candidates if (option := _make(c, factors, needs, budget)) is not None]
    names = [factor.name for factor in factors]
    options = [
        option
        for option in made
        # Un calcul relancé donne le même résultat : seuls comptent les réglages différents.
        if len(option.design.design[names].drop_duplicates() if needs.simulation else option.design.design)
        >= SMALLEST_ANALYSIS
    ]
    if made and not options:
        raise ValueError(
            "Avec si peu de possibilités, un plan d'expérience n'apporte rien : calculez-les toutes et "
            "comparez-les directement. Ajoutez un réglage pour construire un plan."
        )
    if not options:
        raise ValueError(
            "Aucun plan ne convient à ces facteurs. Réduisez le nombre de facteurs ou de niveaux."
        )
    affordable = [option for option in options if option.runs <= budget]
    if affordable:
        best = affordable[0]
    else:
        best = min(options, key=lambda option: option.runs)
        notes.append(
            f"Aucun plan fiable ne tient en {needs.maximum_runs} essais. Le plus petit en demande "
            f"{best.runs} : retirez un facteur ou augmentez la limite."
        )
    if goal == "regler" and not best.config.include_quadratic:
        notes.append(
            "La limite d'essais ne permet pas de chercher un optimum à l'intérieur des plages. "
            "Ce plan montre d'abord les réglages qui comptent."
        )
    return PlanAdvice(best, _alternatives(best, options), notes + _advice_notes(best, needs))


def _any_numeric(factors: list[FactorSpec]) -> bool:
    return any(factor.kind != "categorical" for factor in factors)


def _several_level_candidates(factors: list[FactorSpec], needs: StudyNeeds) -> list[_Candidate]:
    total = prod(len(factor.physical_levels()) for factor in factors)
    candidates = []
    if any(factor.hard_to_change for factor in factors) or total <= 36:
        def build(count: int) -> DesignResult:
            if any(factor.hard_to_change for factor in factors):
                return _grouped(full_factorial(factors), factors, count)
            return replicate_design(full_factorial(factors), count)

        candidates.append(
            _Candidate(
                "Plan factoriel complet",
                build,
                "Toutes les combinaisons sont essayées : c'est le plan le plus simple à lire.",
                [_MAINS, _PAIRS],
                [],
                1 if needs.simulation or total > 12 else 2,
            )
        )
    if not any(factor.hard_to_change for factor in factors):
        reason = f"Essayer les {total} combinaisons serait long : le logiciel choisit les plus instructives."
        candidates += [
            _optimal_candidate(factors, needs, interactions=True, quadratic=False, reason=reason),
            _optimal_candidate(factors, needs, interactions=False, quadratic=False, reason=reason),
        ]
        if needs.simulation and _any_numeric(factors) and total <= _model_size(factors, True, False):
            candidates = [_optimal_candidate(factors, needs, interactions=True, quadratic=False, reason=_BETWEEN)]
    return candidates


def _alternatives(best: PlanOption, options: list[PlanOption]) -> list[tuple[str, PlanOption]]:
    """Une possibilité avec moins d'essais et une avec davantage, si elles existent."""
    cheaper = [option for option in options if option.runs < best.runs]
    richer = [option for option in options if option.runs > best.runs]
    chosen = []
    if cheaper:
        chosen.append(("Avec moins d'essais", max(cheaper, key=lambda option: option.runs)))
    if richer:
        chosen.append(("Avec plus d'essais", min(richer, key=lambda option: option.runs)))
    return chosen


def _hard_note(best: PlanOption, needs: StudyNeeds) -> str:
    """Précision sur le réglage difficile, toujours moins bonne que sur les autres."""
    ratio = best.detectable_hard
    if needs.usual_variation:
        size = f"de {ratio * needs.usual_variation:.3g}".replace(".", ",")
    else:
        size = f"d'environ {ratio:.1f} fois la variation normale des mesures".replace(".", ",")
    text = (
        f"Le réglage difficile se voit moins bien que les autres : il lui faut un effet {size}. Cette "
        "estimation suppose que le refaire décale les mesures autant que leur variation normale."
    )
    if needs.smallest_effect and needs.usual_variation:
        if ratio * needs.usual_variation > abs(needs.smallest_effect) * 1.001:
            text += " C'est plus que l'effet recherché : ajoutez une répétition du plan si possible."
    elif ratio > 4:
        text += " Une répétition de plus améliorerait nettement ce point."
    return text


def _advice_notes(best: PlanOption, needs: StudyNeeds) -> list[str]:
    notes = []
    if best.design.metadata.get("split_plot"):
        notes.append(
            f"Les essais sont regroupés en {best.design.metadata['whole_plots']} groupes pour limiter les "
            "changements du réglage difficile. Chaque groupe demande de refaire vraiment ce réglage, même "
            "si la valeur est la même que dans le groupe précédent."
        )
        if np.isfinite(best.detectable_hard):
            notes.append(_hard_note(best, needs))
    if needs.simulation:
        notes.append(
            "Les essais ne sont pas répétés, car un calcul relancé donne le même résultat. Gardez "
            "quelques calculs en dehors du plan pour vérifier le modèle."
        )
    elif np.isfinite(best.detectable):
        ratio = best.detectable
        text = f"{ratio:.1f}".replace(".", ",")
        others = " pour les réglages faciles à changer" if np.isfinite(best.detectable_hard) else ""
        if needs.usual_variation:
            seen = f"{ratio * needs.usual_variation:.3g}".replace(".", ",")
            notes.append(f"Ce plan a de bonnes chances de montrer un effet d'au moins {seen}{others}.")
            if needs.smallest_effect and ratio * needs.usual_variation > abs(needs.smallest_effect) * 1.001:
                notes.append(
                    "C'est plus que l'effet recherché : il risque de passer inaperçu. Ajoutez des essais "
                    "ou réduisez la variation des mesures."
                )
        else:
            notes.append(
                f"Ce plan a de bonnes chances de montrer un effet d'au moins {text} fois la variation "
                f"normale des mesures (écart-type){others}."
            )
    runs = 3
    if needs.simulation:
        return notes
    if needs.maximum_runs is None or best.runs + runs <= needs.maximum_runs:
        notes.append(f"Prévoyez {runs} essais de plus à la fin, pour confirmer le réglage choisi.")
    else:
        notes.append(
            f"Il restera {max(0, needs.maximum_runs - best.runs)} essai(s) dans votre limite : trois sont "
            "conseillés pour confirmer le réglage choisi."
        )
    return notes
