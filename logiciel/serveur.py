"""Pont local entre les écrans et le moteur. Rien ne sort de l'ordinateur."""

from __future__ import annotations

import base64
import binascii
import copy
import hmac
import json
import logging
import mimetypes
import os
import secrets
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from . import VERSION, cours
from . import etude as study_tools
from .dossier import clean_answers, questions
from .etude import Library, UserError
from .export import excel_file, pdf_file
from .resultats import Analysis

WEB = Path(__file__).parent / "web"
MAX_BODY = 60 * 1024 * 1024
UNDO_STEPS = 40
log = logging.getLogger("plan_experience")


class Session:
    """L'étude ouverte. Chaque action l'enregistre aussitôt sur le disque."""

    def __init__(self, library: Library) -> None:
        self.library = library
        self.lock = threading.RLock()
        self.file: str | None = None
        self.study: dict[str, Any] | None = None
        self.past: list[dict[str, Any]] = []
        self.pending_import: dict[str, Any] | None = None
        self.exported: Path | None = None
        self._analysis: tuple[str, Analysis] | None = None

    # Outils internes ------------------------------------------------------------------

    def _current(self) -> dict[str, Any]:
        if self.study is None:
            raise UserError("Ouvrez d'abord une étude.")
        return self.study

    def _change(self, study: dict[str, Any], *, undo: bool = True) -> dict[str, Any]:
        """Enregistre puis adopte. Si le disque refuse, l'étude ouverte reste inchangée."""
        self.library.save(self.file, study)
        if undo and self.study is not None and self.study != study:
            self.past = [*self.past, self.study][-UNDO_STEPS:]
        self.study = study
        self.pending_import = None
        return self.state()

    def _open(self, name: str, study: dict[str, Any]) -> dict[str, Any]:
        self.file, self.study, self.past, self.pending_import = name, study, [], None
        return self.state()

    def _analyse(self) -> Analysis:
        study = self._current()
        parts = ("factors", "responses", "runs", "simplified", "plan", "needs")
        key = json.dumps([study[part] for part in parts], sort_keys=True)
        if self._analysis is None or self._analysis[0] != key:
            self._analysis = (key, Analysis(study))
        return self._analysis[1]

    def state(self) -> dict[str, Any]:
        if self.study is None:
            return {"study": None, "version": VERSION}
        done = [study_tools.is_done(run) for run in self.study["runs"]]
        return {
            "version": VERSION,
            "study": self.study,
            "file": self.file,
            "missing": study_tools.missing_items(self.study),
            "done": sum(done),
            "complete": bool(done) and all(done),
            "measured": study_tools.has_measurements(self.study),
            "undo": len(self.past),
        }

    # Actions appelées par les écrans --------------------------------------------------

    def do_home(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "studies": self.library.listing(),
            "cases": [
                {**{key: case[key] for key in ("id", "domain", "title", "checked", "source")}, "factors": len(case["factors"])}
                for case in study_tools.use_cases()
            ],
            "folder": str(self.library.folder),
            "current": self.file,
        }

    def do_state(self) -> dict[str, Any]:
        return self.state()

    def do_new(self, kind: str = "blank") -> dict[str, Any]:
        if kind == "blank":
            study = study_tools.blank_study()
            title = "Nouvelle étude"
        elif kind in {"example", "example_blank"}:
            study = study_tools.example_study(measured=kind == "example")
            title = study["name"]
        elif kind.startswith("cas:"):
            study = study_tools.case_study(kind.removeprefix("cas:"))
            title = study["name"]
        else:
            raise UserError("Ce modèle d'étude n'existe pas.")
        name = self.library.new_name(title)
        self.library.save(name, study)
        return self._open(name, study)

    def do_open(self, file: str) -> dict[str, Any]:
        return self._open(file, self.library.load(file))

    def do_describe(self, description: dict[str, Any], confirmed: bool = False) -> dict[str, Any]:
        """Enregistre la description. Changer les réglages périme le plan et ses mesures."""
        old = self._current()
        study = study_tools.clean_description(old, description)

        def identity(item: dict[str, Any]) -> list:
            return [[f[key] for key in ("kind", "low", "high", "levels", "hard")] for f in item["factors"]]

        plan_lost = bool(old["runs"]) and identity(old) != identity(study)
        columns_changed = bool(old["runs"]) and len(old["responses"]) != len(study["responses"])
        values_lost = plan_lost and study_tools.has_measurements(old)
        if columns_changed and not plan_lost:
            values_lost = study_tools.match_values(study, old)
        if values_lost and not confirmed:
            return {
                "confirm": "Ce changement efface les mesures déjà saisies, car elles ne correspondraient "
                "plus au plan. Vous pourrez revenir en arrière avec « Annuler »."
            }
        if plan_lost:
            study.update(plan=None, runs=[], simplified={}, confirmation=None)
        elif columns_changed:
            study.update(simplified={}, confirmation=None)
        if [r["name"] for r in old["responses"]] != [r["name"] for r in study["responses"]]:
            study.update(simplified={}, confirmation=None)
        if old["name"] != study["name"]:
            self.file = self.library.rename(self.file, study["name"])
        return self._change(study)

    def do_advice(self) -> dict[str, Any]:
        study = self._current()
        problems = study_tools.missing_items(study)
        if problems:
            raise UserError(problems[0]["text"])
        advice = study_tools.advice_for(study)
        options = [("Conseillé", advice.best), *advice.alternatives]
        minutes = study["needs"]["minutes"]
        return study_tools.plain(
            {
                "options": [
                    {
                        "label": label,
                        "title": option.title,
                        "runs": option.runs,
                        "minutes": option.runs * minutes if minutes else None,
                        "reason": option.reason,
                        "learns": option.learns,
                        "limits": option.limits,
                        "points": self._points(option),
                    }
                    for label, option in options
                ],
                "notes": advice.notes,
            }
        )

    def _points(self, option: Any) -> list[list[Any]]:
        names = [factor["name"] for factor in self._current()["factors"]]
        return option.design.design[names].to_numpy(dtype=object).tolist()

    def do_choose(self, position: int, confirmed: bool = False) -> dict[str, Any]:
        study = copy.deepcopy(self._current())
        advice = study_tools.advice_for(study)
        options = [advice.best, *(option for _, option in advice.alternatives)]
        if not 0 <= int(position) < len(options):
            raise UserError("Ce plan n'est plus proposé. Rouvrez l'écran « Plan ».")
        if study_tools.has_measurements(study) and not confirmed:
            return {
                "confirm": "Un nouveau plan efface les mesures déjà saisies. Vous pourrez revenir en "
                "arrière avec « Annuler »."
            }
        study_tools.apply_option(study, options[int(position)])
        return self._change(study)

    def do_measure(
        self, run: int, values: list[Any], note: str = "", confirmed: bool = False, skipped: bool = False
    ) -> dict[str, Any]:
        """Enregistre un essai. ``skipped`` accepte qu'il manque des mesures : pièce cassée, essai impossible."""
        study = copy.deepcopy(self._current())
        if not 0 <= int(run) < len(study["runs"]) or len(values) != len(study["responses"]):
            raise UserError("Cet essai n'existe pas dans le plan.")
        cleaned = [
            study_tools.number(value, f"Essai {int(run) + 1}, {response['name']}", not skipped)
            for value, response in zip(values, study["responses"])
        ]
        if not confirmed:
            for position, value in enumerate(cleaned):
                if value is None:
                    continue
                warning = study_tools.unusual_value(study, int(run), position, value)
                if warning:
                    return {"warning": warning}
        study["runs"][int(run)]["values"] = cleaned
        study["runs"][int(run)]["skipped"] = any(value is None for value in cleaned)
        study["runs"][int(run)]["note"] = " ".join(str(note).split())[:300]
        study["confirmation"] = None
        return self._change(study)

    def do_import_preview(self, name: str, content: str) -> dict[str, Any]:
        from doe.storage import read_results_file

        study = self._current()
        if not study["runs"]:
            raise UserError("Choisissez d'abord un plan.")
        if not name.lower().endswith((".xlsx", ".csv")):
            raise UserError("Choisissez un fichier Excel (.xlsx) ou CSV.")
        try:
            table = read_results_file(base64.b64decode(content, validate=True), name)
        except (binascii.Error, ValueError, KeyError, OSError) as error:
            raise UserError(f"« {name} » est illisible. Enregistrez-le en .xlsx et réessayez.") from error
        except Exception as error:  # Un fichier abîmé peut échouer de bien des façons.
            log.warning("Fichier importé illisible", exc_info=error)
            raise UserError(f"« {name} » est illisible. Enregistrez-le en .xlsx et réessayez.") from error
        self.pending_import, changes = study_tools.import_values(study, table)
        self.pending_import["confirmation"] = None
        return {"changes": changes, "replaced": sum(item["before"] is not None for item in changes)}

    def do_import_apply(self) -> dict[str, Any]:
        if self.pending_import is None:
            raise UserError("Choisissez à nouveau le fichier à importer.")
        return self._change(self.pending_import)

    def do_undo(self) -> dict[str, Any]:
        if not self.past:
            raise UserError("Il n'y a rien à annuler.")
        previous = self.past[-1]
        self.library.save(self.file, previous)
        self.study, self.past, self.pending_import = previous, self.past[:-1], None
        return self.state()

    def do_results(self, response: str | None = None) -> dict[str, Any]:
        analysis = self._analyse()
        return analysis.report(response or self._current()["responses"][0]["name"])

    def do_lesson(self, step: str, response: str = "", position: int = 0) -> dict[str, Any]:
        """Le petit cours d'une étape, avec les chiffres de l'étude."""
        study = self._current()
        if step not in cours.STEPS:
            raise UserError("Ce cours n'existe pas.")
        if step == "plan":
            advice = study_tools.advice_for(study)
            options = [advice.best, *(option for _, option in advice.alternatives)]
            option = options[min(max(int(position), 0), len(options) - 1)]
            values = cours.plan_values(option, study["needs"]["simulation"], len(study["factors"]))
        else:
            analysis = self._analyse()
            if response not in analysis.models:
                raise UserError("Cette mesure n'existe pas dans l'étude.")
            values = cours.study_values(analysis, response)
        return {"courses": cours.lesson(step, values)}

    def do_simplify(self, response: str, value: bool) -> dict[str, Any]:
        study = copy.deepcopy(self._current())
        study["simplified"][response] = bool(value)
        study["confirmation"] = None
        return self._change(study)

    def do_best(self) -> dict[str, Any]:
        return self._analyse().best()

    def do_predict(self, settings: dict[str, Any]) -> dict[str, Any]:
        return {"predictions": self._analyse().predict(settings)}

    def do_surface(
        self, response: str, first: str, second: str, settings: dict[str, Any], kind: str
    ) -> dict[str, Any]:
        return self._analyse().surface(response, first, second, settings, kind)

    def do_zone(self, first: str, second: str, settings: dict[str, Any]) -> dict[str, Any]:
        return self._analyse().zone(first, second, settings)

    def do_confirm(self, values: dict[str, list[Any]]) -> dict[str, Any]:
        analysis = self._analyse()
        checks = analysis.confirm(analysis.best()["settings"], values)
        study = copy.deepcopy(self._current())
        kept = {
            name: [study_tools.number(value, name, False) for value in items]
            for name, items in values.items()
            if name in analysis.models
        }
        study["confirmation"] = kept if any(value is not None for items in kept.values() for value in items) else None
        if study != self.study:
            self._change(study)
        return {"checks": checks, "undo": len(self.past)}

    def do_questions(self) -> dict[str, Any]:
        """Questions de contexte pour le rapport, avec les réponses déjà données."""
        study = self._current()
        return {
            "questions": [
                {
                    "id": item.id,
                    "text": item.text,
                    "example": item.example,
                    "answer": study["context"].get(item.id, ""),
                }
                for item in questions(study)
            ]
        }

    def do_context(self, answers: dict[str, Any]) -> dict[str, Any]:
        """Enregistre les réponses. Elles ne changent ni le plan ni les calculs."""
        return self._change({**self._current(), "context": clean_answers(answers)})

    def do_export(self, kind: str) -> dict[str, Any]:
        study = self._current()
        if not study["runs"]:
            raise UserError("Choisissez d'abord un plan.")
        base = study_tools.safe_name(study["name"])
        if kind == "excel":
            path, content = self.library.folder / f"{base}.xlsx", excel_file(study)
        elif kind == "pdf":
            path = self.library.folder / f"Rapport {base}.pdf"
            content = pdf_file(study, self._analyse())
        else:
            raise UserError("Ce format n'existe pas.")
        try:
            study_tools.write_file(path, content)
        except OSError as error:
            raise UserError(
                f"« {path.name} » n'a pas pu être écrit. S'il est ouvert dans un autre logiciel, "
                "fermez-le et réessayez."
            ) from error
        self.exported = path
        return {"path": str(path), "name": path.name}

    def do_show(self, target: str) -> dict[str, Any]:
        """Ouvre le dernier fichier créé, ou le dossier des études, avec Windows."""
        path = self.exported if target == "export" else self.library.folder
        if path is None or not path.exists():
            raise UserError("Ce fichier n'existe plus.")
        if os.name == "nt":
            try:
                os.startfile(path)
            except OSError as error:
                raise UserError(
                    f"Windows n'a pas de logiciel pour ouvrir « {path.name} ». Le fichier est dans {path.parent}."
                ) from error
        elif sys.platform != "darwin" and os.environ.get("DISPLAY"):
            subprocess.Popen(["xdg-open", str(path)])
        return {}


def _handler(session: Session, token: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "PlanExperience"
        sys_version = ""

        def log_message(self, format: str, *args: Any) -> None:
            log.debug(format, *args)

        def _send(self, status: int, content: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
                "connect-src 'self'; frame-ancestors 'self'",
            )
            self.end_headers()
            self.wfile.write(content)

        def _local(self) -> bool:
            """Refuse un site web qui viserait ce port sous un autre nom."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            return host in {"127.0.0.1", "localhost"}

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if not self._local():
                return self._send(403, b"", "text/plain")
            if path == "/plotly.js":
                from plotly.offline import get_plotlyjs

                return self._send(200, get_plotlyjs().encode("utf-8"), "text/javascript; charset=utf-8")
            target = (WEB / (path.lstrip("/") or "index.html")).resolve()
            if not target.is_relative_to(WEB.resolve()) or not target.is_file():
                return self._send(404, b"", "text/plain")
            kinds = {".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".woff2": "font/woff2"}
            kind = kinds.get(target.suffix) or mimetypes.guess_type(target.name)[0] or "text/plain"
            if kind.startswith("text/"):
                kind += "; charset=utf-8"
            return self._send(200, target.read_bytes(), kind)

        def do_POST(self) -> None:
            size = int(self.headers.get("Content-Length") or 0)
            if size > MAX_BODY:
                self.close_connection = True
                return self._send(413, b"", "text/plain")
            body = self.rfile.read(size)
            if not self._local() or not hmac.compare_digest(self.headers.get("X-Jeton") or "", token):
                return self._send(403, b"", "text/plain")
            action = getattr(session, "do_" + urlsplit(self.path).path.removeprefix("/api/"), None)
            if action is None:
                return self._send(404, b"", "text/plain")
            try:
                with session.lock:
                    answer = action(**json.loads(body or b"{}"))
            except UserError as error:
                answer = {"error": str(error)}
            except Exception:
                log.exception("Action en échec : %s", self.path)
                answer = {
                    "error": "Le logiciel n'a pas pu faire ce calcul. Vos mesures sont enregistrées. "
                    "Le détail est dans le fichier « journal.txt » du dossier des études."
                }
            content = json.dumps(study_tools.plain(answer), ensure_ascii=False).encode("utf-8")
            return self._send(200, content, "application/json; charset=utf-8")

    return Handler


def start(library: Library, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    """Démarre le pont sur un port libre et renvoie l'adresse à ouvrir dans la fenêtre."""
    token = secrets.token_urlsafe(24)
    server = ThreadingHTTPServer(("127.0.0.1", port), _handler(Session(library), token))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/#{token}"
