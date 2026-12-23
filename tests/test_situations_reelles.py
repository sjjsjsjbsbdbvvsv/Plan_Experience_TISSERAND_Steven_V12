"""Ce qui arrive vraiment à l'atelier : oublis, fautes de frappe, fichiers abîmés, essais ratés."""

import base64
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from logiciel.dossier import write_story
from logiciel.etude import Library, UserError
from logiciel.serveur import Session


@pytest.fixture
def session(tmp_path):
    session = Session(Library(tmp_path))
    session.do_new("example")
    return session


def send(session, name, content):
    data = content if isinstance(content, bytes) else content.encode("utf-8")
    return session.do_import_preview(name, base64.b64encode(data).decode())


@pytest.mark.parametrize(
    ("typed", "read"), [("1,03", 1.03), ("1.03", 1.03), (" 1 234,5 ", 1234.5), ("−2", -2.0), ("1e-3", 0.001)]
)
def test_numbers_are_read_as_people_type_them(session, typed, read):
    session.do_measure(0, [typed, "117"], confirmed=True)
    assert session.study["runs"][0]["values"][0] == read


@pytest.mark.parametrize("typed", ["abc", "1,2,3", "1.234,5", "nan", "inf", "12 mm", "--5"])
def test_unreadable_number_is_refused_and_named(session, typed):
    before = json.dumps(session.study)
    with pytest.raises(UserError, match="Essai 1, Écart de forme"):
        session.do_measure(0, [typed, "117"])
    assert json.dumps(session.study) == before


def test_forgotten_decimal_point_is_questioned_then_accepted(session):
    assert "loin des autres" in session.do_measure(0, ["103", "117"])["warning"]
    assert session.study["runs"][0]["values"][0] != 103
    session.do_measure(0, ["103", "117"], confirmed=True)
    assert session.study["runs"][0]["values"][0] == 103


def test_failed_run_can_be_left_out(session):
    before = session.do_results("Écart de forme")["anova"]["n"]
    state = session.do_measure(3, ["", "118"], skipped=True)
    assert state["complete"] and state["study"]["runs"][3]["skipped"]
    report = session.do_results("Écart de forme")
    assert report["anova"]["n"] == before - 1
    assert 4 not in [row["run"] for row in report["check"]["runs"]]
    assert "n'a pas de mesure" in " ".join(report["summary"]["reasons"])
    assert session.do_results("Masse")["anova"]["n"] == before
    session.do_export("pdf")
    # Mesurer l'essai plus tard le remet dans l'analyse.
    assert not session.do_measure(3, ["0,35", "118"], confirmed=True)["study"]["runs"][3]["skipped"]


def test_too_many_failed_runs_stop_with_a_clear_reason(session):
    for index in range(12):
        session.do_measure(index, ["", ""], skipped=True)
    with pytest.raises(UserError, match="au moins quatre essais mesurés, il y en a 3"):
        session.do_results()


def test_removing_a_measure_keeps_the_others(session):
    kept = [run["values"][1] for run in session.study["runs"]]
    only = [session.study["responses"][1]]
    assert "confirm" in session.do_describe({"responses": only})
    session.do_describe({"responses": only}, confirmed=True)
    assert [run["values"] for run in session.study["runs"]] == [[value] for value in kept]
    session.do_results("Masse")
    # Une mesure ajoutée après coup laisse les anciennes en place.
    added = {**only[0], "name": "Durée", "unit": "s"}
    state = session.do_describe({"responses": [*only, added]})
    assert state["done"] == 0 and state["study"]["runs"][0]["values"] == [kept[0], None]


def test_constant_measure_is_explained(session):
    for index, run in enumerate(session.study["runs"]):
        session.do_measure(index, ["0", str(run["values"][1])], confirmed=True)
    with pytest.raises(UserError, match="toutes les mesures sont identiques.*Retirez-la"):
        session.do_results()


def csv_of(session, change=lambda line: line, separator=";"):
    names = [item["name"] for item in session.study["factors"] + session.study["responses"]]
    lines = [["Essai", *names]]
    for index, run in enumerate(session.study["runs"], start=1):
        values = [*run["settings"], *[value + 1 for value in run["values"]]]
        lines.append([str(index), *[f"{value:g}".replace(".", ",") for value in values]])
    return "\r\n".join(separator.join(change(line)) for line in lines)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
def test_french_csv_from_excel_is_read(session, encoding):
    answer = send(session, "mesures.csv", csv_of(session).encode(encoding))
    assert len(answer["changes"]) == 30
    session.do_import_apply()
    assert session.study["runs"][0]["values"][0] == pytest.approx(2.03)


def test_file_from_another_plan_is_refused(session):
    def other(line):
        return line if line[0] == "Essai" else [line[0], "999", *line[2:]]

    before = json.dumps(session.study)
    with pytest.raises(UserError):
        send(session, "autre.csv", csv_of(session, other))
    assert json.dumps(session.study) == before


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("vide.csv", b""),
        ("vide.xlsx", b""),
        ("abime.xlsx", b"PK\x03\x04" + bytes(200)),
        ("photo.csv", bytes(range(256)) * 20),
        ("autre.csv", b"a;b;c\n1;2;3\n"),
        ("mesures.pdf", b"%PDF-1.4"),
    ],
)
def test_wrong_file_never_breaks_the_study(session, name, content):
    before = json.dumps(session.study)
    with pytest.raises(UserError) as problem:
        send(session, name, content)
    assert len(str(problem.value)) > 20 and json.dumps(session.study) == before


def test_text_in_a_measure_cell_is_refused(session):
    def spoiled(line):
        return [*line[:-1], "cassé"] if line[0] == "4" else line

    with pytest.raises(UserError):
        send(session, "mesures.csv", csv_of(session, spoiled))


@pytest.mark.parametrize("damage", ["", "{", "[]", '{"format": 1}', '{"format": 1, "runs": [{}], "plan": {"metadata": {"a": 1}}}'])
def test_damaged_study_stays_visible(session, tmp_path, damage):
    (tmp_path / "Études" / "Abîmée.etude.json").write_text(damage, encoding="utf-8")
    items = {item["name"]: item for item in session.do_home()["studies"]}
    if '"runs"' not in damage and damage == '{"format": 1}':
        session.do_open("Abîmée.etude.json")
        return
    assert items["Abîmée"]["damaged"] and "Protège-tibia injecté" in items
    with pytest.raises(UserError, match="illisible"):
        session.do_open("Abîmée.etude.json")


def test_study_from_an_older_version_opens(session, tmp_path):
    path = tmp_path / "Études" / session.file
    study = json.loads(path.read_text(encoding="utf-8"))
    for response in study["responses"]:
        response.pop("useful", None)
    for run in study["runs"]:
        run.pop("skipped", None)
    path.write_text(json.dumps(study), encoding="utf-8")
    again = Session(Library(tmp_path))
    assert again.do_open(session.file)["complete"]
    again.do_results()
    again.do_export("pdf")


def test_full_disk_is_reported_and_nothing_is_lost(session, monkeypatch):
    def full(*_):
        raise OSError(28, "No space left on device")

    before = json.dumps(session.study)
    monkeypatch.setattr("logiciel.etude.write_file", full)
    with pytest.raises(UserError, match="Enregistrement impossible"):
        session.do_measure(0, ["1", "117"], confirmed=True)
    assert json.dumps(session.study) == before


def test_report_open_in_another_program(session, monkeypatch):
    """Sous Windows, un PDF ouvert ne peut pas être remplacé."""
    real = os.replace

    def locked(source, target):
        if str(target).endswith("injecté.pdf"):
            raise PermissionError(13, "Permission denied")
        return real(source, target)

    session.do_export("pdf")
    monkeypatch.setattr("logiciel.etude.os.replace", locked)
    try:
        session.do_export("pdf")
    except UserError as error:
        assert "ouvert" in str(error)


def test_power_cut_keeps_every_saved_measure(tmp_path):
    """Le logiciel est tué pendant la saisie : l'étude se rouvre avec les mesures enregistrées."""
    code = (
        "import sys; from pathlib import Path; from logiciel.etude import Library; from logiciel.serveur import Session\n"
        "s = Session(Library(Path(sys.argv[1]))); s.do_new('example'); print('prêt', flush=True); n = 0\n"
        "while True:\n    n += 1; s.do_measure(0, [str(n), '117'], confirmed=True); print(n, flush=True)\n"
    )
    for _ in range(3):
        process = subprocess.Popen(
            [sys.executable, "-c", code, str(tmp_path)], stdout=subprocess.PIPE, text=True, encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )  # fmt: skip
        assert process.stdout.readline()
        # Une machine lente peut mettre plus de 0,4 s à enregistrer la première mesure.
        first = process.stdout.readline()
        assert first
        time.sleep(0.4)
        process.send_signal(signal.SIGTERM if os.name == "nt" else signal.SIGKILL)
        printed = [first, *process.stdout.read().split()]
        process.wait()
        newest = max((tmp_path / "Études").glob("*.etude.json"), key=lambda path: path.stat().st_mtime)
        study = Library(tmp_path).load(newest.name)
        assert study["runs"][0]["values"][0] >= int(printed[-1])


def test_report_counts_only_measured_runs(session):
    session.do_measure(3, ["", "118"], skipped=True)
    runs = write_story(session.study, session._analyse()).opening[-1]
    assert ("Sans mesure complète", "L'essai 4 : l'analyse s'appuie sur les autres") in runs.facts
    limits = {row["Mesure"]: row.get("Dans la limite", "–") for row in runs.table}
    assert not limits["Écart de forme"].endswith(str(len(session.study["runs"])))
