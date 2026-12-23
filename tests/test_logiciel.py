"""Le logiciel Windows, sans sa fenêtre : actions, enregistrement, calculs et sécurité."""

from __future__ import annotations

import base64
import dataclasses
import http.client
import json
import re

import pytest

from logiciel import cours
from logiciel.dossier import write_story
from logiciel.etude import Library, UserError, advice_for, safe_name
from logiciel.serveur import WEB, Session, start


@pytest.fixture
def session(tmp_path):
    return Session(Library(tmp_path))


@pytest.fixture
def measured(session):
    session.do_new("example")
    return session


def describe(session, **changes):
    factors = [
        {"name": "Pression", "unit": "bar", "kind": "quantitative", "low": "20", "high": "40", "levels": [], "hard": False},
        {"name": "Matière", "unit": "", "kind": "categorical", "low": None, "high": None, "levels": "A, B", "hard": False},
    ]
    responses = [{"name": "Force", "unit": "N", "goal": "maximize", "limit": "12,5", "target": None, "tolerance": None}]
    return session.do_describe({"name": "Essai", "factors": factors, "responses": responses, **changes})


def fill(session, value):
    names = [factor["name"] for factor in session.study["factors"]]
    for index, run in enumerate(session.study["runs"]):
        settings = dict(zip(names, run["settings"]))
        answer = session.do_measure(index, [value(index, settings)], confirmed=True)
    return answer


def test_lessons_open_without_internet():
    """Le logiciel n'exécute aucun script écrit dans une page, et rien ne doit venir d'ailleurs."""
    folder = WEB / "formation"
    pages = sorted(folder.glob("niveau-*.html"))
    screens = (WEB / "app.js").read_text(encoding="utf-8")
    assert len(pages) == len(re.findall(r'"Environ \d+ minutes', screens)) == 3
    for page in pages:
        text = page.read_text(encoding="utf-8")
        script = page.with_suffix(".js").read_text(encoding="utf-8")
        assert not re.search(r"<script>|<style>|\son\w+=", text)
        assert not re.search(r"https?://", text + script)
        for link in re.findall(r'(?:src|href)="([^"]+)"', text) + re.findall(r"[0-9a-f]{12}\.\w+", script):
            assert (folder / link).resolve().is_file(), link


def test_example_gives_the_published_statistics(measured):
    """Hoang, Pham et Tran, Scientific Reports, 2026 : R², R² ajusté et R² prédit imprimés."""
    anova = measured.do_results("Écart de forme")["anova"]
    assert [round(anova[key], 4) for key in ("r2", "r2_adjusted", "r2_predicted")] == [0.9935, 0.9819, 0.8979]
    proved = {row["source"] for row in anova["rows"] if row["verdict"] == "Effet prouvé"}
    assert {"Pression de maintien", "Temps de refroidissement", "Pression de maintien × Temps de refroidissement"} <= proved
    assert measured.do_results("Écart de forme")["summary"]["ranking"][0] == "Pression de maintien"


def test_best_setting_is_inside_ranges_and_beats_the_runs(measured):
    best = measured.do_best()
    for factor in measured.study["factors"]:
        assert factor["low"] <= best["settings"][factor["name"]] <= factor["high"]
    assert best["predictions"][1]["mean"] >= max(run["values"][1] for run in measured.study["runs"]) - 0.1


def test_every_lesson_is_filled_in(measured):
    for step in cours.STEPS:
        for response in ("Écart de forme", "Masse"):
            text = json.dumps(measured.do_lesson(step, response), ensure_ascii=False)
            assert not re.search(r"\bnan\b|\bNone\b", text)
            assert not [part for part in text.split('"') if "{" in part and "}" in part and " " in part.strip("{}[], :")]


def test_blank_study_from_description_to_report(session, tmp_path):
    session.do_new()
    state = describe(session)
    assert state["missing"] == [] and state["study"]["responses"][0]["limit"] == 12.5
    session.do_choose(0)
    fill(session, lambda i, s: 10 + (s["Pression"] - 30) / 5 + (s["Matière"] == "B") + 0.1 * (-1) ** i)
    best = session.do_best()
    assert best["settings"] == {"Pression": 40, "Matière": "B"}
    session.do_confirm({"Force": [13, 13.1, None]})
    for kind, start_bytes in (("pdf", b"%PDF"), ("excel", b"PK")):
        name = session.do_export(kind)["name"]
        assert "Essai" in name and (tmp_path / name).read_bytes().startswith(start_bytes)


@pytest.mark.parametrize("goal", ["regler", "comprendre", "robustesse"])
@pytest.mark.parametrize("simulation", [False, True])
def test_each_goal_reaches_results(session, goal, simulation):
    session.do_new()
    describe(session, needs={"goal": goal, "simulation": simulation, "extremes_risky": False, "maximum_runs": "", "minutes": ""})
    for position in range(len(session.do_advice()["options"])):
        session.do_choose(position, confirmed=True)
        fill(session, lambda i, s: 10 + s["Pression"] / 7 + (s["Matière"] == "B") + (0 if simulation else 0.2 * (i % 3)))
        session.do_results()
        session.do_best()
        for step in cours.STEPS:
            session.do_lesson(step, "Force", position)
        session.do_export("pdf")


def test_single_factor_and_many_factors(session):
    session.do_new()
    one = [{"name": "Temps", "unit": "s", "kind": "quantitative", "low": 1, "high": 9, "levels": [], "hard": False}]
    describe(session, factors=one)
    session.do_choose(0)
    fill(session, lambda i, s: 20 - (s["Temps"] - 5) ** 2 / 4 + 0.05 * (i % 2))
    assert session.do_results()["interactions"] == []
    session.do_export("pdf")
    many = [{**one[0], "name": f"R{i}", "hard": i == 0} for i in range(7)]
    session.do_describe({"factors": many}, confirmed=True)
    session.do_choose(0, confirmed=True)
    fill(session, lambda i, s: s["R0"] + 2 * s["R1"] + 0.3 * (i % 4))
    session.do_results()
    session.do_export("pdf")


def test_measurements_are_on_disk_at_once_and_can_be_undone(session, tmp_path):
    session.do_new("example_blank")
    session.do_choose(0)
    session.do_measure(0, ["1,03", "117,41"])
    file = session.file
    again = Session(Library(tmp_path))
    assert again.do_open(file)["study"]["runs"][0]["values"] == [1.03, 117.41]
    assert session.do_undo()["done"] == 0


def test_destructive_changes_ask_first(measured):
    before = json.dumps(measured.study)
    factors = json.loads(json.dumps(measured.study["factors"]))
    factors[0]["high"] = 50
    assert "confirm" in measured.do_describe({"factors": factors})
    assert "confirm" in measured.do_choose(0)
    assert json.dumps(measured.study) == before


def test_excel_round_trip_matches_runs_whatever_the_order(measured, tmp_path):
    from openpyxl import load_workbook

    measured.do_export("excel")
    path = next(tmp_path.glob("*.xlsx"))
    expected = [run["values"] for run in measured.study["runs"]]
    book = load_workbook(path)
    sheet = book.worksheets[0]
    head = next(row for row in range(1, 10) if sheet.cell(row, 1).value and sheet.cell(row, 3).value)
    rows = [[cell.value for cell in row] for row in sheet.iter_rows(min_row=head + 1)]
    for index, row in enumerate(reversed(rows)):
        for column, value in enumerate(row, start=1):
            sheet.cell(head + 1 + index, column).value = value
    book.save(path)
    for index in range(len(expected)):
        measured.study["runs"][index]["values"] = [None, None]
    measured.do_import_preview(path.name, base64.b64encode(path.read_bytes()).decode())
    measured.do_import_apply()
    assert [run["values"] for run in measured.study["runs"]] == expected


def test_damaged_files_give_a_clear_message(measured):
    with pytest.raises(UserError, match="illisible"):
        measured.do_import_preview("mesures.xlsx", base64.b64encode(b"abime").decode())
    with pytest.raises(UserError):
        measured.do_open("../secret.etude.json")


def test_file_follows_the_study_name(session, tmp_path):
    session.do_new()
    describe(session, name="Pièce A/B : essai")
    assert [path.name for path in (tmp_path / "Études").iterdir()] == ["Pièce A B essai.etude.json"]
    assert safe_name("CON") != "CON" and safe_name(" .. ") == "Étude"


def test_server_refuses_strangers(tmp_path):
    server, address = start(Library(tmp_path))
    token = address.split("#")[1]
    port = server.server_address[1]

    def ask(method, path, headers=None, body=None):
        link = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        link.request(method, path, body=body, headers=headers or {})
        answer = link.getresponse()
        return answer.status, answer.read()

    try:
        assert ask("POST", "/api/home", {"X-Jeton": token}, "{}")[0] == 200
        assert ask("POST", "/api/home", {"X-Jeton": "faux"}, "{}")[0] == 403
        assert ask("POST", "/api/home", {}, "{}")[0] == 403
        assert ask("GET", "/", {"Host": "exemple.com"})[0] == 403
        assert ask("GET", "/")[0] == 200
        assert ask("GET", "/../etude.py")[0] == 404
        assert ask("POST", "/api/_change", {"X-Jeton": token}, "{}")[0] == 404
    finally:
        server.shutdown()


def test_hard_factor_tells_when_to_reset(session):
    session.do_new()
    names = ["Température", "Pression", "Temps"]
    factors = [
        {"name": n, "unit": "", "kind": "quantitative", "low": 0, "high": 10, "levels": [], "hard": n == names[0]}
        for n in names
    ]
    describe(session, factors=factors, needs={"goal": "comprendre", "simulation": False, "extremes_risky": False, "maximum_runs": "", "minutes": ""})
    session.do_choose(0)
    plots = [run["plot"] for run in session.study["runs"]]
    assert None not in plots and len(set(plots)) > 2
    fill(session, lambda i, s: s["Pression"] + plots[i] % 2 + 0.3 * (i % 3))
    assert session.do_results()["anova"]["split_plot"]
    session.do_export("pdf")


def _story(session):
    return write_story(session.study, session._analyse())


def test_report_tells_the_whole_study(measured):
    story = _story(measured)
    assert [chapter.id for chapter in story.opening] == ["contexte", "reglages", "plan", "essais"]
    assert [chapter.id for chapter in story.closing] == ["conclusion", "suite"]
    # Le récit doit pouvoir être confié tel quel à un autre rédacteur.
    text = json.dumps(dataclasses.asdict(story), ensure_ascii=False)
    for wanted in ("Polypropylène", "De 25 à 45", "Box-Behnken, 15 essais", "0,35", "essai 4", "Réduire l'écart"):
        assert wanted in text
    assert not re.search(r"\bnan\b|\bNone\b", text)
    assert "Il reste à le confirmer" in story.summary.lead


def test_context_answers_are_kept_and_change_no_result(measured):
    before = measured._analyse()
    study = measured.do_context({"incidents": " Arrêt  <2 h>\n\n reprise ", "reason": "", "inconnu": "x"})["study"]
    assert study["context"] == {"incidents": "Arrêt <2 h>\nreprise"}
    assert measured._analyse() is before
    assert Library(measured.library.folder).load(measured.file)["context"] == study["context"]
    answers = {item["id"]: item["answer"] for item in measured.do_questions()["questions"]}
    assert answers["incidents"].startswith("Arrêt") and answers["reason"] == ""
    assert "reprise" in json.dumps(dataclasses.asdict(_story(measured)), ensure_ascii=False)
    assert measured.do_undo()["study"]["context"]["material"].startswith("Polypropylène")
    with pytest.raises(UserError, match="trop longue"):
        measured.do_context({"reason": "a" * 1001})
    measured.do_export("pdf")


def test_verdict_follows_limits_and_confirmation(measured):
    def limits(form, weight):
        shapes = [{**item, "limit": value} for item, value in zip(measured.study["responses"], (form, weight))]
        measured.do_describe({"responses": shapes})

    def confirm(gap):
        measured.do_confirm({item["response"]: [item["mean"] + gap] * 3 for item in measured.do_best()["predictions"]})

    limits(0.7, 118)
    assert _story(measured).summary.lead.startswith("Un réglage tient les limites")
    confirm(0)
    story = _story(measured)
    assert "l'ont vérifié" in story.summary.lead and story.closing[1].bullets == ["Le réglage conseillé peut être appliqué."]
    confirm(5)
    story = _story(measured)
    assert "s'écartent" in story.summary.lead and "Cherchez pourquoi" in story.closing[1].bullets[0]
    limits(0.01, 130)
    assert _story(measured).summary.lead.startswith("Aucun réglage ne tient")


def test_study_without_effect_gives_no_advice(session):
    session.do_new()
    describe(session)
    session.do_choose(0)
    noise = [10.2, 9.7, 10.1, 9.9, 10.3, 9.8, 10.0, 10.1, 9.6]
    fill(session, lambda i, s: noise[i % 9])
    assert "ne démontre l'effet d'aucun réglage" in _story(session).summary.lead
    session.do_export("pdf")


def test_impossible_plan_is_explained_and_never_breaks_the_report(session, measured):
    kept = measured.do_describe({"needs": {"goal": "robustesse", "maximum_runs": 20}})
    assert kept["study"]["runs"]
    hard = [{**measured.study["factors"][0], "hard": True}, *measured.study["factors"][1:]]
    with pytest.raises(UserError, match="difficile à changer"):
        advice_for({**measured.study, "factors": hard})
    study = {**measured.study, "factors": hard}
    assert write_story(study, measured._analyse()).opening[2].bullets == []


def test_a_plan_too_small_to_analyse_is_never_offered(session):
    session.do_new()
    describe(session, factors=[{"name": "A", "kind": "categorical", "levels": "X, Y, Z"}], needs={"goal": "comprendre", "simulation": True})
    with pytest.raises(UserError, match="n'apporte rien"):
        session.do_advice()


def test_simulation_with_one_number_never_repeats_a_run(session):
    session.do_new()
    one = [{"name": "Épaisseur", "kind": "quantitative", "low": 10, "high": 20}]
    describe(session, factors=one, needs={"goal": "regler", "simulation": True})
    session.do_choose(0)
    values = sorted(run["settings"][0] for run in session.study["runs"])
    assert values == [10, 12.5, 15, 17.5, 20]
    fill(session, lambda i, settings: 20 - (settings["Épaisseur"] - 16) ** 2)
    assert session.do_best()["settings"]["Épaisseur"] == pytest.approx(16, abs=0.2)
    # Le modèle est exact : ses arrondis de calcul ne sont pas des essais inhabituels.
    assert not next(iter(session._analyse().diagnostics.values())).influence["Alerte_globale"].any()
    session.do_export("pdf")
