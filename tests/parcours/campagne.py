"""Campagne de robustesse : chaque sorte de plan, de la description au rapport, avec des mesures difficiles.

Usage : python tests/parcours/campagne.py [--rapport N] [--processus N] [--part n/N]
Demande aussi pymupdf, pour relire les rapports.
Chaque étude passe par les mêmes actions que les écrans. Une seule erreur fait échouer la campagne.
"""

from __future__ import annotations

import argparse
import base64
import itertools
import json
import re
import sys
import tempfile
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pymupdf

sys.path.insert(0, str(Path(__file__).parents[2]))

from logiciel import cours
from logiciel.etude import Library, UserError
from logiciel.serveur import Session

# Réglages : n = nombre, c2 et c3 = choix, d = nombre difficile à changer.
SHAPES = ["n", "nn", "nnn", "nnnn", "nnnnn", "nnnnnn", "nnnnnnnn", "nc2", "nnc2", "nnc3", "c2c3", "nnnc2c2", "dn", "dnn", "dnnn", "dnc2", "ddnn"]
GOALS = ["regler", "comprendre", "robustesse"]
DATA = ["normal", "manque", "bruit", "aberrant", "minuscule", "enorme", "arrondi", "negatif"]
EXPECTED_REFUSALS = (
    "Tous vos facteurs sont difficiles",
    "Une étude de robustesse n'accepte",
    "Aucun plan ne convient",
    "Avec un seul réglage et quelques choix",
)


def factors_of(shape: str) -> list[dict]:
    items, index = [], 0
    while index < len(shape):
        sort = shape[index]
        width = 2 if sort == "c" else 1
        name = f"Réglage {chr(65 + len(items))}"
        blank = {"name": name, "unit": "", "kind": "quantitative", "low": None, "high": None, "levels": [], "hard": False}
        if sort == "c":
            items.append({**blank, "kind": "categorical", "levels": ["PP", "PA 6", "PC/ABS"][: int(shape[index + 1])]})
        else:
            low, high = [("0,5", "2,5"), ("200", "240"), ("-10", "30"), ("1000", "5000")][len(items) % 4]
            items.append({**blank, "unit": "°C", "low": low, "high": high, "hard": sort == "d"})
        index += width
    return items


def measures(study: dict, kind: str, simulation: bool, random: np.random.Generator) -> list[list]:
    names, rows = study["factors"], []
    coded = []
    for run in study["runs"]:
        row = []
        for factor, value in zip(names, run["settings"]):
            if factor["kind"] == "categorical":
                row.append(factor["levels"].index(value) - 0.5)
            else:
                row.append((2 * value - factor["low"] - factor["high"]) / (factor["high"] - factor["low"]))
        coded.append(row)
    x = np.array(coded, dtype=float)
    y = 50 + 6 * x[:, 0] + (3 * x[:, 0] * x[:, 1] - 2 * x[:, 1] ** 2 if x.shape[1] > 1 else 0)
    if not simulation:
        y = y + random.normal(0, {"bruit": 15}.get(kind, 0.6), len(y))
    second = 100 - y / 3 + (0 if simulation else random.normal(0, 0.4, len(y)))
    if kind == "aberrant":
        y[len(y) // 2] += 60
    scale = {"minuscule": 1e-6, "enorme": 1e6}.get(kind, 1)
    y = y * scale - (200 if kind == "negatif" else 0)
    if kind == "arrondi":
        y = np.round(y / 5) * 5
    rows = [[float(a), float(b)] for a, b in zip(y, second)]
    if kind == "manque":
        rows[1] = [None, None]
        rows[-1][1] = None
    return rows


def check_text(value, where: str) -> None:
    text = json.dumps(value, ensure_ascii=False, allow_nan=False)
    text = re.sub(r'"bdata": "[^"]*"', "", text)
    if found := re.search(r"\b(nan|None|NaN|inf|Traceback|X1:X2)\b", text):
        place = found.start()
        raise AssertionError(f"{where} : « {found[0]} » dans …{text[max(0, place - 80) : place + 40]}…")


def one_study(job: tuple) -> tuple[tuple, int, str]:
    number, shape, goal, simulation, budget, kind, with_report = job
    warnings.filterwarnings("ignore")
    done, where = 0, "description"
    try:
        with tempfile.TemporaryDirectory() as folder:
            session = Session(Library(Path(folder)))
            session.do_new()
            responses = [
                {"name": "Retrait", "unit": "mm", "goal": "minimize", "limit": None, "target": None, "tolerance": None, "useful": 1},
                {"name": "Masse nette", "unit": "g", "goal": "target", "limit": None, "target": "83", "tolerance": "2", "useful": None},
            ]
            if number % 4 == 1:
                # Une exigence à respecter, tenable ou non selon les études.
                responses[1] |= {"goal": "limit", "floor": None if number % 8 == 1 else "80", "limit": "83"}
            needs = {"goal": goal, "maximum_runs": budget, "simulation": simulation, "extremes_risky": number % 3 == 0, "minutes": "5"}
            session.do_describe({"name": f"Étude {number}", "factors": factors_of(shape), "responses": responses, "needs": needs})
            where = "conseil"
            try:
                count = len(session.do_advice()["options"])
            except (UserError, ValueError) as error:
                if any(text in str(error) for text in EXPECTED_REFUSALS):
                    return job, 0, ""
                raise
            for position in range(count):
                where = f"plan {position}"
                session.do_choose(position, confirmed=True)
                title = session.study["plan"]["title"]
                random = np.random.default_rng(number)
                for index, row in enumerate(measures(session.study, kind, simulation, random)):
                    text = ["" if v is None else repr(v).replace(".", ",") for v in row]
                    session.do_measure(index, text, confirmed=True, skipped=None in row)
                assert session.state()["complete"]
                for response in ("Retrait", "Masse nette"):
                    where = f"{title}, résultats de {response}"
                    report = session.do_results(response)
                    check_text({k: v for k, v in report.items()}, where)
                    assert report["summary"]["findings"] or report["summary"]["confidence"].startswith("Pas")
                    for step in cours.STEPS:
                        where = f"{title}, cours {step}"
                        check_text(session.do_lesson(step, response, position), where)
                    if report["can_simplify"]:
                        where = f"{title}, modèle simple"
                        session.do_simplify(response, True)
                        check_text(session.do_results(response), where)
                where = f"{title}, réglage"
                best = session.do_best()
                check_text(best, where)
                numbers = [f["name"] for f in session.study["factors"] if f["kind"] == "quantitative"]
                if len(numbers) > 1:
                    where = f"{title}, surface"
                    for chart in ("contour", "surface"):
                        check_text(session.do_surface("Retrait", *numbers[:2], best["settings"], chart), where)
                    check_text(session.do_zone(*numbers[:2], best["settings"]), where)
                where = f"{title}, confirmation"
                expected = {p["response"]: p["mean"] for p in best["predictions"]}
                check_text(session.do_confirm({name: [mean, None, mean] for name, mean in expected.items()}), where)
                if with_report:
                    where = f"{title}, rapport"
                    session.do_context({item["id"]: f"Réponse {item['id']}" for item in session.do_questions()["questions"][number % 2 :: 2]})
                    session.do_export("pdf")
                    pages = pymupdf.open(next(Path(folder).glob("*.pdf")))
                    check_text(" ".join(page.get_text() for page in pages), where)
                    session.do_export("excel")
                    file = next(Path(folder).glob("*.xlsx"))
                    where = f"{title}, réimport"
                    answer = session.do_import_preview(file.name, base64.b64encode(file.read_bytes()).decode())
                    assert not answer["changes"], answer["changes"][:3]
                done += 1
        return job, done, ""
    except Exception as error:
        return job, done, f"{where} : {type(error).__name__} : {error}\n{traceback.format_exc(limit=-3)}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rapport", type=int, default=4, help="un rapport PDF toutes les N études")
    parser.add_argument("--processus", type=int, default=4)
    parser.add_argument("--part", default="1/1", help="n/N : ne joue qu'une part des études")
    options = parser.parse_args()
    grid = itertools.product(SHAPES, GOALS, [False, True], ["", "8", "16"], range(2))
    jobs = [
        (number, shape, goal, simulation, budget, DATA[(number * 5 + again) % len(DATA)], number % options.rapport == 0)
        for number, (shape, goal, simulation, budget, again) in enumerate(grid)
    ]
    part, parts = map(int, options.part.split("/"))
    jobs = jobs[part - 1 :: parts]
    plans, refused, failures = 0, 0, []
    with ProcessPoolExecutor(options.processus) as pool:
        for count, (job, done, problem) in enumerate(pool.map(one_study, jobs), start=1):
            if count % 50 == 0:
                print(f"{count} études sur {len(jobs)}", flush=True)
            plans += done
            refused += not done and not problem
            if problem:
                failures.append((job, problem))
                print("ÉCHEC", job, problem, flush=True)
    print(f"{len(jobs)} études, {plans} plans menés jusqu'au bout, {refused} refus expliqués, {len(failures)} échecs")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
