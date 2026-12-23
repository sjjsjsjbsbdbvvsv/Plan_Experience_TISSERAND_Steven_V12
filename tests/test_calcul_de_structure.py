"""Exigences d'un cahier des charges et résultats de simulation, sur une poutre dont la réponse est connue."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
import pytest

from doe import ResponseGoal
from doe.conclusions import RELIABLE, conclude, usual_error
from doe.confirmation import assess_confirmation
from doe.diagnostics import compute_diagnostics
from doe.formatting import simulation_words
from doe.modeling import AnalysisConfig, fit_doe_model, fit_on_best_scale
from doe.optimization import optimize_responses
from logiciel.dossier import write_story
from logiciel.etude import Library
from logiciel.serveur import Session

FORCE, MODULUS, DENSITY = 50, 2300, 1.05e-3


def stress(height, width, length):
    return 6 * FORCE * length / (width * height**2)


def deflection(height, width, length):
    return 4 * FORCE * length**3 / (MODULUS * width * height**3)


def mass(height, width, length):
    return DENSITY * height * width * length


@pytest.fixture
def session(tmp_path):
    return Session(Library(tmp_path))


def limit(name, unit, low=None, high=None):
    return {"name": name, "unit": unit, "goal": "limit", "floor": low, "limit": high}


def cantilever(session, most_stress, most_deflection, simulation=True, noise=0.0):
    """Plaque encastrée : la contrainte et la flèche ont une limite, la masse doit être la plus petite."""
    session.do_new()
    ranges = [("Épaisseur", 4, 8), ("Largeur", 20, 40), ("Longueur", 80, 120)]
    session.do_describe(
        {
            "name": "Plaque",
            "factors": [{"name": n, "unit": "mm", "kind": "quantitative", "low": a, "high": b} for n, a, b in ranges],
            "responses": [
                limit("Contrainte", "MPa", high=most_stress),
                limit("Flèche", "mm", high=most_deflection),
                {"name": "Masse", "unit": "g", "goal": "minimize"},
            ],
            "needs": {"goal": "regler", "maximum_runs": "", "simulation": simulation},
        }
    )
    session.do_choose(0)
    random = np.random.default_rng(1)
    for index, run in enumerate(session.study["runs"]):
        values = [rule(*run["settings"]) * (1 + noise * random.normal()) for rule in (stress, deflection, mass)]
        session.do_measure(index, [repr(round(value, 4)) for value in values], confirmed=True)
    return session.do_best()


def test_lightest_part_that_holds_is_found(session):
    best = cantilever(session, 30, 6)
    settings = list(best["settings"].values())
    grid = np.array(np.meshgrid(np.linspace(4, 8, 81), np.linspace(20, 40, 81), np.linspace(80, 120, 21))).reshape(3, -1)
    holds = (stress(*grid) <= 30) & (deflection(*grid) <= 6)
    assert best["reachable"] and not best["blocking"]
    assert best["predictions"][0]["digits"] == 1  # entre 22,6 et 23,2, et non entre 23 et 23
    assert stress(*settings) <= 30 and deflection(*settings) <= 6
    assert mass(*settings) <= 1.02 * mass(*grid)[holds].min()


def test_powers_of_dimensions_use_the_multiplicative_scale(session):
    cantilever(session, 30, 6)
    models = session._analyse().models
    assert all(model.transform == "log" for model in models.values())
    report = session.do_results("Flèche")
    assert report["anova"]["multiplicative"]
    # Les écrans restent dans l'unité de l'utilisateur.
    assert [run["observed"] for run in report["check"]["runs"]] == pytest.approx(
        [run["values"][1] for run in session.study["runs"]]
    )
    assert min(p["mean"] for p in session.do_predict({"Épaisseur": 8, "Largeur": 40, "Longueur": 80})["predictions"]) > 0


def test_real_measures_keep_the_ordinary_scale(session):
    cantilever(session, 60, 30, simulation=False, noise=0.02)
    assert all(model.transform is None for model in session._analyse().models.values())


def test_a_requirement_out_of_reach_is_named(session):
    best = cantilever(session, 8, 6)
    assert not best["reachable"]
    assert len(best["blocking"]) == 1
    assert "« Contrainte »" in best["blocking"][0] and "élargir la plage" in best["blocking"][0]
    # Faute de mieux, le réglage le plus proche de la limite : la pièce la plus rigide.
    assert best["settings"] == {"Épaisseur": 8, "Largeur": 40, "Longueur": 80}
    story = write_story(session.study, session._analyse())
    assert story.summary.lead.startswith("Aucun réglage ne tient toutes les limites")
    assert best["blocking"][0] in story.closing[0].bullets


def test_requirements_that_oppose_each_other_are_named(session):
    cantilever(session, 30, 6)
    responses = [limit("Contrainte", "MPa", high=12), limit("Flèche", "mm"), limit("Masse", "g", high=10)]
    responses[1] |= {"floor": 0.1}
    session.do_describe({"responses": responses}, confirmed=True)
    best = session.do_best()
    assert not best["reachable"]
    assert "pas toutes ensemble" in best["blocking"][0]


def test_only_limits_gives_a_comfortable_setting(session):
    cantilever(session, 30, 6)
    responses = [limit("Contrainte", "MPa", 10, 40), limit("Flèche", "mm", high=20), limit("Masse", "g", high=25)]
    session.do_describe({"responses": responses}, confirmed=True)
    best = session.do_best()
    assert best["reachable"]
    assert {item["status"] for item in best["predictions"]} == {"Conforme"}


def test_simulation_is_checked_by_one_calculation(session):
    best = cantilever(session, 30, 6)
    settings = list(best["settings"].values())
    true = {"Contrainte": [stress(*settings)], "Flèche": [deflection(*settings)], "Masse": [mass(*settings)]}
    checks = session.do_confirm(true)["checks"]
    assert all(item["confirmed"] and item["within_limit"] for item in checks)
    assert "Trois essais" not in checks[0]["message"]
    wrong = session.do_confirm(true | {"Flèche": [12]})["checks"][1]
    assert wrong["confirmed"] is False and "maillage" in wrong["message"]


def test_limit_needs_a_value(session):
    session.do_new()
    state = session.do_describe({"responses": [limit("Contrainte", "MPa")]})
    assert any("limite à respecter" in item["text"] for item in state["missing"])
    state = session.do_describe({"responses": [limit("Contrainte", "MPa", 5, 2)]})
    assert any("plus petit" in item["text"] for item in state["missing"])


def test_structure_case_asks_for_the_requirements(session):
    state = session.do_new("cas:structure")
    assert state["study"]["needs"]["simulation"]
    assert sum("limite à respecter" in item["text"] for item in state["missing"]) == 2


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("L'essai 7 et cet essai", "Le calcul 7 et ce calcul"),
        ("un nouvel essai, trois essais", "un nouveau calcul, trois calculs"),
        ("Plan d'essais", "Plan de calculs"),
        ("moins d’essais, l’essai", "moins de calculs, le calcul"),
    ],
)
def test_simulation_words(text, expected):
    assert simulation_words(text) == expected


def test_goal_texts_and_marks():
    goal = ResponseGoal("y", "range", -np.inf, np.nan, 30)
    assert goal.marks == [30] and goal.text(str) == "au plus 30"
    assert ResponseGoal("y", "range", 1, np.nan, 3).marks == [1, 3]


def test_confirmation_of_a_simulation_does_not_ask_for_three_runs():
    answer = assess_confirmation([10], predicted_mean=10, prediction_low=9, prediction_high=11, deterministic=True)
    assert answer.status == "Confirmé" and "essai" not in answer.message


def fit_simulation(design, values, factors):
    from doe import AnalysisConfig, compute_diagnostics, conclude, fit_doe_model

    table = design.assign(y=values)
    result = fit_doe_model(table, response="y", factors=factors, config=AnalysisConfig(deterministic=True))
    return conclude(result, compute_diagnostics(result))


def test_dominant_setting_is_named_when_the_model_cannot_be_checked():
    import pandas as pd

    corners = pd.DataFrame([(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], columns=list("ABC")).astype(float)
    extra = corners["A"] * corners["B"] * corners["C"]
    answer = fit_simulation(corners, 10 * corners["A"] + corners["B"] + 4 * extra, list("ABC"))
    assert answer.confidence == "À prendre avec prudence"
    assert answer.findings[0].startswith("A semble dominer")
    assert not answer.ranking and "Relancer les mêmes calculs n'apprendrait rien" in answer.next_step


def test_same_settings_with_different_results_are_reported():
    import pandas as pd

    grid = pd.DataFrame([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)] * 2, columns=list("AB")).astype(float)
    values = 10 * grid["A"] + 5 * grid["B"]
    assert not any("mêmes réglages" in text for text in fit_simulation(grid, values, list("AB")).confidence_reasons)
    values[12] += 3
    assert any("maillage a changé" in text for text in fit_simulation(grid, values, list("AB")).confidence_reasons)


def _simulated(design: np.ndarray, values: np.ndarray, *, quadratic: bool):
    names = [f"x{i}" for i in range(design.shape[1])]
    data = pd.DataFrame(design, columns=names).assign(y=values)
    config = AnalysisConfig(include_interactions=False, include_quadratic=quadratic, deterministic=True)
    return fit_on_best_scale(data, response="y", factors=names, config=config, model_units="coded")


def test_log_scale_needs_to_hold_without_any_single_run():
    design = np.array(list(product((-1.0, 0.0, 1.0), repeat=2)))
    law = np.exp(1 + 1.2 * design[:, 0] - 0.9 * design[:, 1])
    assert _simulated(design, law, quadratic=False).config.transform == "log"
    # Quatre calculs pour trois coefficients : sans l'un d'eux, plus rien ne vérifie le choix.
    corners = np.array(list(product((-1.0, 1.0), repeat=2)))
    few = np.exp(1 + 1.2 * corners[:, 0] - 0.9 * corners[:, 1])
    assert _simulated(corners, few, quadratic=False).config.transform != "log"


def test_settings_beyond_the_target_are_ranked_by_predicted_value():
    x = np.linspace(-1, 1, 9)
    data = pd.DataFrame({"x": x, "y": 10 + 5 * x})
    model = fit_doe_model(
        data, response="y", factors=["x"], config=AnalysisConfig(include_quadratic=False), model_units="coded"
    )
    for goal, expected in (("maximize", 1.0), ("minimize", -1.0)):
        # Cible facile : la moitié de la plage la dépasse déjà.
        aim = ResponseGoal("y", goal, 5 if goal == "maximize" else 10, 10, 15)
        found = optimize_responses({"y": model}, [aim], samples=500, top_n=1).iloc[0]
        assert found["x"] == expected


BOX_BEHNKEN = [
    *((a, b, 0.0) for a, b in product((-1.0, 1.0), repeat=2)),
    *((a, 0.0, b) for a, b in product((-1.0, 1.0), repeat=2)),
    *((0.0, a, b) for a, b in product((-1.0, 1.0), repeat=2)),
    (0.0, 0.0, 0.0),
]


def test_single_center_does_not_prevent_a_conclusion():
    # Poutre calculée une seule fois au centre : ce calcul fixe les courbures et ne peut pas être vérifié.
    design = np.array(BOX_BEHNKEN)
    height, width, length = 10 + 2 * design[:, 0], 25 + 5 * design[:, 1], 200 + 50 * design[:, 2]
    names = ["Epaisseur", "Largeur", "Longueur"]
    data = pd.DataFrame(design, columns=names).assign(Fleche=deflection(height, width, length))
    config = AnalysisConfig(include_quadratic=True, deterministic=True)
    result = fit_on_best_scale(data, response="Fleche", factors=names, config=config, model_units="coded")
    assert result.config.transform == "log"
    assert result.fit_statistics["R2_predit"] > 0.999
    assert any("ne peut pas être vérifié" in text for text in result.warnings)
    conclusion = conclude(result, compute_diagnostics(result))
    assert conclusion.confidence == RELIABLE
    assert {(name,) for name in names} <= set(conclusion.demonstrated)

    # Avec de vrais essais, le R² prédit reste incalculable, comme dans les autres logiciels.
    real = fit_doe_model(
        data, response="Fleche", factors=names, config=AnalysisConfig(include_quadratic=True), model_units="coded"
    )
    assert np.isnan(real.fit_statistics["R2_predit"])


def test_corner_never_visited_by_the_plan_is_noticed():
    names = ["x", "y", "z"]
    config = AnalysisConfig(include_quadratic=True, deterministic=True)
    corner = pd.DataFrame([[-1.0, -1.0, -0.6], [0.0, 0.0, 0.0], [1.0, 0.0, -1.0]], columns=names)
    full = [*product((-1.0, 0.0, 1.0), repeat=3)]
    for runs, expected in ((BOX_BEHNKEN, [True, False, False]), (full, [False, False, False])):
        data = pd.DataFrame(runs, columns=names)
        data["r"] = (10 + data["x"]) * (20 + data["y"]) * (5 + data["z"])
        result = fit_on_best_scale(
            data, response="r", factors=names, config=config, model_units="coded",
            factor_metadata={name: {"low": 100, "high": 200} for name in names},
        )  # fmt: skip
        assert result.beyond_runs(150 + 50 * corner).tolist() == expected


def planks():
    """Contrainte d'une planche, en 1/épaisseur², pour cinq cœurs. Le maillage fait varier un peu les valeurs."""
    cores = {"Plein": 45.0, "Triangle": 260.0, "Carré": 270.0, "Hexagone": 370.0, "Octogone": 290.0}
    waves = np.sin(np.arange(15) * 2.3)
    rows = [
        (code, core, value * (45 / (45 + 15 * code)) ** 2 * (1 + 0.06 * waves[3 * i + j]))
        for i, (core, value) in enumerate(cores.items())
        for j, code in enumerate((-1.0, 0.0, 1.0))
    ]
    return pd.DataFrame(rows, columns=["Épaisseur", "Cœur", "Contrainte"])


def test_scale_never_predicts_below_zero_when_the_logarithm_does_as_well():
    options = {
        "response": "Contrainte",
        "factors": ["Épaisseur", "Cœur"],
        "categorical_factors": ["Cœur"],
        "config": AnalysisConfig(include_quadratic=True, deterministic=True),
        "model_units": "coded",
        "factor_metadata": {"Épaisseur": {"low": 30, "high": 60}},
    }
    data = planks()
    ordinary = fit_doe_model(data, **options)
    assert ordinary.predicts_below_zero()
    assert any("valeurs négatives" in reason for reason in conclude(ordinary, compute_diagnostics(ordinary)).confidence_reasons)
    chosen = fit_on_best_scale(data, **options)
    assert chosen.transform == "log"
    assert not chosen.predicts_below_zero()
    # Une mesure qui descend vraiment sous zéro ne déclenche rien.
    signed = data.assign(Contrainte=data["Contrainte"] - 200)
    assert not fit_doe_model(signed, **options).predicts_below_zero()


def test_impossible_prediction_is_never_shown_as_safe(session, monkeypatch):
    """Quand le logarithme n'est pas retenu, l'écran avertit au lieu d'annoncer une limite tenue."""
    import logiciel.resultats as screens

    monkeypatch.setattr(screens, "fit_on_best_scale", fit_doe_model)
    session.do_new()
    session.do_describe(
        {
            "name": "Planche",
            "factors": [
                {"name": "Épaisseur", "unit": "mm", "low": 30, "high": 60},
                {"name": "Cœur", "kind": "categorical", "levels": "Plein, Triangle, Carré, Hexagone, Octogone"},
            ],
            "responses": [limit("Contrainte", "MPa", high=100)],
            "needs": {"goal": "regler", "simulation": True},
        }
    )
    session.do_choose(0)
    values = {"Plein": 45.0, "Triangle": 260.0, "Carré": 270.0, "Hexagone": 370.0, "Octogone": 290.0}
    for index, run in enumerate(session.study["runs"]):
        thickness, core = run["settings"]
        session.do_measure(index, [repr(values[core] * (45 / float(thickness)) ** 2)], confirmed=True)
    grid = [{"Épaisseur": h, "Cœur": "Plein"} for h in range(30, 61, 2)]
    items = [session.do_predict(settings)["predictions"][0] for settings in grid]
    impossible = [item for item in items if item["low"] <= 0]
    assert impossible
    assert all("sous zéro" in item["doubt"] for item in impossible)


def test_a_change_of_a_percentage_is_given_in_points():
    options = {
        "response": "Contrainte",
        "factors": ["Épaisseur", "Cœur"],
        "categorical_factors": ["Cœur"],
        "config": AnalysisConfig(include_quadratic=True, deterministic=True),
        "model_units": "coded",
        "factor_metadata": {"Épaisseur": {"low": 30, "high": 60, "unit": "mm"}},
    }
    result = fit_on_best_scale(planks(), **options)
    finding = next(
        text for text in conclude(result, compute_diagnostics(result), unit="%").findings if text.startswith("Épaisseur")
    )
    # La contrainte varie comme 1/épaisseur² : de 30 à 60 mm, elle est divisée par 4.
    assert " points en moyenne, soit divisé par 4" in finding
    assert "%" not in finding
    assert "% de la valeur" in usual_error(result, "%")
    ordinary = fit_doe_model(planks(), **options)
    assert usual_error(ordinary, "%").endswith("points.")
