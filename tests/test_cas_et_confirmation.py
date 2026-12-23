"""Cas d'usage, prévision à confirmer, valeurs arrondies et études de la version précédente."""

import shutil
from pathlib import Path

import pytest

from doe.formatting import measure_text, useful_digits
from logiciel.dossier import write_story
from logiciel.etude import Library, missing_items, use_cases
from logiciel.serveur import Session


@pytest.fixture
def session(tmp_path):
    return Session(Library(tmp_path))


@pytest.mark.parametrize("case", use_cases(), ids=lambda case: case["id"])
def test_every_use_case_leads_to_a_plan(session, case):
    study = session.do_new(f"cas:{case['id']}")["study"]
    # Seule une exigence peut manquer : le logiciel ne connaît pas le cahier des charges.
    assert all(item["field"].endswith(("target", "tolerance", "limit")) for item in missing_items(study))
    given = {"target": {"target": 80, "tolerance": 5}, "limit": {"limit": 30}}
    responses = [{**r, **given.get(r["goal"], {})} for r in study["responses"]]
    session.do_describe({"responses": responses})
    best = session.do_advice()["options"][0]
    assert best["runs"] <= case["maximum_runs"]
    assert session.do_choose(0)["study"]["case"]["caution"] == case["caution"]


def test_use_case_least_checked_says_so():
    assert [case["id"] for case in use_cases() if not case["checked"]] == ["injection", "structure"]
    # Sans étude publiée derrière lui, un exemple doit le dire.
    assert all(case["source"] or "ne viennent pas d'une étude" in case["caution"] for case in use_cases())


def test_prediction_of_a_model_that_misses_an_effect_must_be_confirmed(session):
    session.do_new("example")
    doubts = {item["response"]: item["doubt"] for item in session.do_best()["predictions"]}
    assert "ne suit pas assez bien" in doubts["Masse"]
    analysis = session._analyse()
    closing = write_story(session.study, analysis).closing[0]
    assert any("Prévision de « Masse » à confirmer" in text for text in closing.bullets)


def test_showing_the_confirmation_screen_changes_nothing(session):
    session.do_new("example")
    assert session.do_confirm({})["undo"] == 0
    assert session.do_confirm({"Masse": [None, None, None]})["undo"] == 0
    assert session.study["confirmation"] is None
    assert session.do_confirm({"Masse": ["119,1"]})["undo"] == 1


@pytest.mark.parametrize(
    ("values", "digits"),
    [([1.03, 0.49, 0.9], 2), ([117.41, 118.32], 2), ([412, 655.25], 0), ([5, 9], 0), ([0.123456789, 0.62345], 3), ([], 0)],
)
def test_values_keep_only_meaningful_decimals(values, digits):
    assert useful_digits(values) == digits


@pytest.mark.parametrize(
    ("value", "digits", "text"), [(0.5216, 2, "0,52"), (-0.001, 2, "0,00"), (-3.26, 1, "−3,3"), (2.5e-9, 11, "2,5e−09")]
)
def test_measure_text(value, digits, text):
    assert measure_text(value, digits) == text


def test_study_of_the_previous_version_opens_with_its_confirmation(session):
    session.library.studies.mkdir(parents=True)
    name = "Étude de la version 13.0.0.etude.json"
    shutil.copy(Path(__file__).parent / "etude_13.0.0.etude.json", session.library.studies / name)
    state = session.do_open(name)
    assert state["complete"] and state["study"]["case"] is None
    checks = session.do_confirm(state["study"]["confirmation"])["checks"]
    assert all(item["confirmed"] for item in checks)
    session.do_export("pdf")
