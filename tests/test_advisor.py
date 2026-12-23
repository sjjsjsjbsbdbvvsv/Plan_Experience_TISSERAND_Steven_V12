"""Conseil de plan et conclusions en français."""

import numpy as np
import pytest

from doe import (
    FactorSpec,
    LinearConstraint,
    StudyNeeds,
    advise_plan,
    compute_diagnostics,
    conclude,
    fit_doe_model,
)
from doe.conclusions import CAREFUL, RELIABLE, UNUSABLE
from doe.designs import code_physical


def settings(count, **options):
    return [FactorSpec(f"R{index + 1}", low=20, high=40, **options) for index in range(count)]


def measure(advice, factors, response, noise=0.3, seed=1, option=None):
    option = option or advice.best
    names = [factor.name for factor in factors]
    data = code_physical(option.design.design, factors)
    data["Masse"] = response(data) + np.random.default_rng(seed).normal(0, noise, len(data))
    result = fit_doe_model(
        data,
        response="Masse",
        factors=names,
        categorical_factors=[factor.name for factor in factors if factor.kind == "categorical"],
        config=option.config,
        model_units="coded",
        factor_metadata={
            factor.name: {"low": factor.low, "high": factor.high, "unit": "°C", "levels": factor.levels}
            for factor in factors
        },
    )
    return result, conclude(result, compute_diagnostics(result), unit="g")


@pytest.mark.parametrize("goal", ["comprendre", "regler", "robustesse"])
@pytest.mark.parametrize("budget", [None, 16])
def test_every_common_study_gets_a_buildable_plan(goal, budget):
    for count in (1, 2, 3, 4, 5, 6, 8, 12):
        advice = advise_plan(settings(count), StudyNeeds(goal, budget))
        assert advice.best.reason and advice.best.learns
        assert len(advice.alternatives) <= 2
        if budget and advice.best.runs > budget:
            assert any("Aucun plan fiable ne tient" in note for note in advice.notes)


@pytest.mark.parametrize(
    ("goal", "count", "options", "title"),
    [
        ("comprendre", 3, {}, "Plan factoriel complet"),
        ("comprendre", 5, {}, "Plan fractionnaire détaillé"),
        ("comprendre", 7, {}, "Plan fractionnaire économique"),
        ("comprendre", 7, {"maximum_runs": 15}, "Plackett-Burman"),
        ("regler", 3, {}, "Plan composite centré"),
        ("regler", 3, {"extremes_risky": True}, "Box-Behnken"),
        ("regler", 7, {}, "Plan fractionnaire économique"),
        ("robustesse", 4, {}, "Taguchi L8"),
        ("comprendre", 3, {"forbidden": [{"R1": 40, "R2": 40}]}, "Plan sur mesure (D-optimal)"),
    ],
)
def test_choice_follows_the_method(goal, count, options, title):
    assert advise_plan(settings(count), StudyNeeds(goal, **options)).best.title == title


def test_many_factors_and_an_optimum_are_handled_in_two_steps():
    advice = advise_plan(settings(7), StudyNeeds("regler"))
    assert "deux temps" in advice.notes[0]


def test_categories_with_several_levels_are_supported():
    factors = [*settings(2), FactorSpec("Matière", kind="categorical", levels=["ABS", "PA", "PP"])]
    for goal in ("comprendre", "regler"):
        advice = advise_plan(factors, StudyNeeds(goal))
        _, conclusion = measure(
            advice, factors, lambda d: 20 + 3 * d["R1"] + d["Matière"].map({"ABS": 0, "PA": 6, "PP": 0})
        )
        assert set(conclusion.ranking) >= {"R1", "Matière"}
        assert any("avec PA" in text for text in conclusion.findings)


def test_forbidden_settings_stay_out_of_the_plan():
    factors = settings(3)
    needs = StudyNeeds("regler", constraints=[LinearConstraint({"R1": 1, "R2": 1}, upper=70)])
    design = advise_plan(factors, needs).best.design.design
    assert (design["R1"] + design["R2"] <= 70).all()


def test_hard_factor_leads_to_grouped_runs_and_the_right_analysis():
    factors = [FactorSpec("R1", low=20, high=40, hard_to_change=True), *settings(3)[1:]]
    advice = advise_plan(factors)
    assert advice.best.design.metadata["split_plot"]
    result, _ = measure(advice, factors, lambda d: 20 + 3 * d["R2"])
    assert result.split_plot is not None


def test_repeats_grow_until_the_wanted_effect_is_visible():
    needs = StudyNeeds(smallest_effect=1.0, usual_variation=1.0)
    best = advise_plan(settings(3), needs).best
    assert best.runs == 40 or best.detectable <= 1.0
    limited = advise_plan(settings(3), StudyNeeds(maximum_runs=16, smallest_effect=1.0, usual_variation=1.0))
    assert limited.best.runs == 16
    assert any("passer inaperçu" in note for note in limited.notes)


def test_simulation_never_repeats_a_calculation():
    for count in (2, 3, 4, 6):
        for goal in ("comprendre", "regler"):
            best = advise_plan(settings(count), StudyNeeds(goal, simulation=True)).best
            assert not best.design.design[[f"R{i + 1}" for i in range(count)]].duplicated().any()


def test_conclusion_says_what_counts_in_workshop_units():
    factors = settings(3)
    advice = advise_plan(factors)
    _, conclusion = measure(
        advice, factors, lambda d: 50 + 3 * d["R1"] - 2 * d["R2"] + 1.5 * d["R1"] * d["R2"]
    )
    assert conclusion.ranking == ["R1", "R2"]
    assert conclusion.findings[0].startswith("R1 compte : passer de 20 à 40 °C augmente Masse de")
    assert "diminue" in conclusion.findings[1]
    assert "R1 et R2 interagissent" in conclusion.interactions[0]
    assert conclusion.confidence in (RELIABLE, CAREFUL)
    assert "trois essais" in conclusion.next_step


def test_conclusion_rarely_invents_an_effect():
    factors = settings(3)
    advice = advise_plan(factors)
    answers = [measure(advice, factors, lambda d: 50 + 0 * d["R1"], seed=seed)[1] for seed in range(40)]
    silent = [answer for answer in answers if not answer.ranking]
    # Au seuil de 5 % par effet, environ une étude sans effet sur cinq donne une fausse alerte.
    assert len(silent) >= 26
    assert all(answer.confidence == UNUSABLE for answer in silent)
    assert all("Élargissez" in answer.next_step for answer in silent)


def test_hidden_curve_leads_to_a_response_surface_and_is_not_reported_twice():
    factors = settings(4)
    _, conclusion = measure(
        advise_plan(factors), factors, lambda d: 50 + 3 * d["R1"] - 4 * d["R1"] ** 2
    )
    assert "plan composite" in conclusion.next_step
    surface = settings(3)
    _, found = measure(
        advise_plan(surface, StudyNeeds("regler")), surface, lambda d: 50 + 3 * d["R1"] - 4 * d["R1"] ** 2
    )
    assert "plan composite" not in found.next_step
    assert "courbe" in found.findings[0]


def test_economic_plan_never_claims_a_confounded_interaction():
    factors = settings(6)
    advice = advise_plan(factors)
    answers = [
        measure(
            advice, factors, lambda d: 50 + 3 * d["R1"] + 3 * d["R2"] + 3 * d["R1"] * d["R2"], seed=seed
        )[1]
        for seed in range(40)
    ]
    assert all(set(answer.ranking[:2]) == {"R1", "R2"} for answer in answers)
    assert all(answer.interactions == [] for answer in answers)
    assert np.mean([len(answer.ranking) - 2 for answer in answers]) / 4 < 0.12
    assert sum("second plan" in answer.next_step for answer in answers) >= 30


def test_simplified_model_predicts_better():
    factors = settings(6)
    result, conclusion = measure(
        advise_plan(factors), factors, lambda d: 50 + 2 * d["R1"] + 2 * d["R4"], noise=1.0, seed=2
    )
    assert conclusion.simplified is not None
    assert (
        conclusion.simplified.fit_statistics["R2_predit"] > result.fit_statistics["R2_predit"]
    )


def test_wrong_measurement_is_named_without_false_alarms():
    factors = settings(4)
    advice = advise_plan(factors)
    alarms = 0
    for seed in range(40):
        _, conclusion = measure(advice, factors, lambda d: 50 + 3 * d["R1"], seed=seed)
        alarms += any("écarte" in reason for reason in conclusion.confidence_reasons)
    assert alarms <= 6

    def typing_error(data):
        return 50 + 3 * data["R1"] + 30 * (data["RunOrder"] == 7)

    _, conclusion = measure(advice, factors, typing_error)
    assert any("essai 7 s'écarte" in reason for reason in conclusion.confidence_reasons)
    assert "refaites cet essai" in conclusion.next_step


def _alone_runs(option, factors):
    """Essais que les autres ne permettent pas de prévoir, pour le modèle du plan."""
    names = [factor.name for factor in factors]
    data = option.design.coded_design[names].assign(y=np.arange(option.runs, dtype=float))
    result = fit_doe_model(
        data,
        response="y",
        factors=names,
        categorical_factors=[factor.name for factor in factors if factor.kind == "categorical"],
        config=option.config,
        model_units="coded",
    )
    exog = np.asarray(result.model.model.exog)
    return int(np.sum(np.diag(exog @ np.linalg.pinv(exog)) > 1 - 1e-8))


@pytest.mark.parametrize("simulation", [True, False])
@pytest.mark.parametrize("goal", ["comprendre", "regler"])
@pytest.mark.parametrize("choices", [(3,), (5, 4), (3, 5)])
def test_every_run_of_a_custom_plan_can_be_checked(simulation, goal, choices):
    """Cinq matériaux, quatre cœurs et une épaisseur donnaient deux essais invérifiables sur 38."""
    factors = [FactorSpec("Épaisseur", low=20, high=60)]
    factors += [
        FactorSpec(f"Choix {index}", kind="categorical", levels=[f"n{level}" for level in range(count)])
        for index, count in enumerate(choices)
    ]
    advice = advise_plan(factors, StudyNeeds(goal, simulation=simulation))
    for option in [advice.best, *(option for _, option in advice.alternatives)]:
        assert _alone_runs(option, factors) == 0


def test_two_factor_simulation_keeps_runs_to_check_the_model():
    factors = [FactorSpec(name, low=1, high=2) for name in "AB"]
    best = advise_plan(factors, StudyNeeds("comprendre", simulation=True)).best
    assert best.runs <= 9
    assert _alone_runs(best, factors) == 0
