from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal

from .designs import FactorSpec

StudyGoal = Literal["Comprendre les effets", "Cribler les facteurs", "Optimiser", "Robustesse"]


@dataclass(slots=True)
class PlanRecommendation:
    plan_label: str
    runs: int
    reason: str
    warnings: list[str] = field(default_factory=list)
    settings: dict[str, object] = field(default_factory=dict)


def _levels_count(factor: FactorSpec) -> int:
    return len(factor.physical_levels())


def _next_power_of_two(value: int) -> int:
    return 1 if value <= 1 else 2 ** math.ceil(math.log2(value))


def _taguchi_choice(factors: list[FactorSpec]) -> tuple[str, int]:
    counts = [_levels_count(factor) for factor in factors]
    maximum = max(counts, default=2)
    k = len(factors)
    if maximum <= 2:
        for name, runs, capacity in [("L4", 4, 3), ("L8", 8, 7), ("L16", 16, 15)]:
            if k <= capacity:
                return name, runs
        raise ValueError("Plus de 15 facteurs à deux niveaux : aucune table Taguchi disponible.")
    if maximum <= 3:
        if k <= 4:
            return "L9", 9
        if k <= 7 and sum(count == 2 for count in counts) <= 1:
            return "L18", 18
        if k <= 13:
            return "L27", 27
    raise ValueError("Les niveaux définis ne correspondent pas aux tables Taguchi disponibles.")


def recommend_plan(
    factors: list[FactorSpec],
    *,
    objective: StudyGoal = "Comprendre les effets",
    maximum_runs: int | None = None,
) -> PlanRecommendation:
    """Recommandation volontairement simple pour le parcours guidé.

    Le moteur expert reste disponible pour choisir manuellement un autre plan.
    """
    if not factors:
        raise ValueError("Définissez au moins un facteur.")

    k = len(factors)
    counts = [_levels_count(factor) for factor in factors]
    all_two_level = all(count == 2 for count in counts)
    all_quantitative = all(factor.kind in {"quantitative", "integer"} for factor in factors)
    full_runs = math.prod(counts)
    maximum_runs = maximum_runs if maximum_runs and maximum_runs > 0 else None

    if objective == "Optimiser" and all_quantitative and 2 <= k <= 5:
        runs = 2**k + 2 * k + 5
        warnings: list[str] = []
        if maximum_runs is not None and runs > maximum_runs:
            warnings.append(
                f"Le CCD recommandé nécessite environ {runs} essais, au-dessus de la limite de {maximum_runs}. "
                "Commencez par un plan factoriel pour identifier les facteurs importants."
            )
            if all_two_level and full_runs <= maximum_runs:
                return PlanRecommendation(
                    "Factoriel complet",
                    full_runs,
                    "Le budget ne permet pas encore une surface de réponse. Le plan complet permet d'identifier les effets et interactions avant l'optimisation.",
                    warnings,
                    {"center_points": 3, "replicates": 1},
                )
        return PlanRecommendation(
            "Plan composite centré (CCD)",
            runs,
            "Un modèle quadratique est adapté pour rechercher un optimum à l'intérieur du domaine.",
            warnings,
            {"center_points": 5, "replicates": 1, "alpha_mode": "Face centrée"},
        )

    if objective == "Robustesse":
        table, runs = _taguchi_choice(factors)
        warnings = [
            "Une étude robuste exige des répétitions ou des conditions de bruit représentatives. "
            "Définissez ces conditions dans le protocole atelier."
        ]
        return PlanRecommendation(
            "Taguchi",
            runs,
            f"La table {table} réduit le nombre d'essais et permet une étude orientée robustesse.",
            warnings,
            {"taguchi_name": table, "replicates": 2},
        )

    if objective == "Cribler les facteurs" or (k >= 5 and all_two_level):
        runs = _next_power_of_two(k + 1)
        warnings = ["Le criblage priorise les effets principaux ; certaines interactions ne seront pas séparées."]
        if maximum_runs is not None and runs > maximum_runs:
            warnings.append(f"La limite de {maximum_runs} essais est inférieure aux {runs} essais nécessaires.")
        return PlanRecommendation(
            "Criblage Hadamard",
            runs,
            "Le nombre de facteurs justifie un plan de criblage économique.",
            warnings,
            {"hadamard_runs": runs, "center_points": 0, "replicates": 1},
        )

    if all_two_level and k <= 4:
        warnings = []
        if maximum_runs is not None and full_runs > maximum_runs:
            runs = _next_power_of_two(k + 1)
            warnings.append(
                f"Le plan complet nécessiterait {full_runs} essais. Un criblage de {runs} essais respecte mieux la contrainte, avec moins d'information sur les interactions."
            )
            return PlanRecommendation(
                "Criblage Hadamard",
                runs,
                "Le budget ne permet pas le plan factoriel complet.",
                warnings,
                {"hadamard_runs": runs, "center_points": 0, "replicates": 1},
            )
        return PlanRecommendation(
            "Factoriel complet",
            full_runs,
            "Toutes les combinaisons sont étudiées : effets principaux et interactions sont directement interprétables.",
            warnings,
            {"center_points": 0, "replicates": 1},
        )

    if full_runs <= 81 and (maximum_runs is None or full_runs <= maximum_runs):
        return PlanRecommendation(
            "Factoriel complet",
            full_runs,
            "Le nombre total de combinaisons reste compatible avec une étude complète.",
            [],
            {"replicates": 1},
        )

    table, runs = _taguchi_choice(factors)
    return PlanRecommendation(
        "Taguchi",
        runs,
        f"Le plan complet demanderait {full_runs} essais. La table {table} constitue un compromis économique.",
        ["Vérifiez l'affectation des interactions importantes avant de conclure."],
        {"taguchi_name": table, "replicates": 1},
    )
