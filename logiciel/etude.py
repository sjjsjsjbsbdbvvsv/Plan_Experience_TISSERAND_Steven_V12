"""Une étude : sa description, son plan, ses mesures, et leur enregistrement sur le disque."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from doe import FactorSpec, PlanAdvice, PlanOption, StudyNeeds, advise_plan
from doe.designs import DesignResult
from doe.storage import OBSERVATION_COLUMN, merge_imported_results

FORMAT = 1
EXTENSION = ".etude.json"
EXAMPLES = Path(__file__).parent / "exemples"


class UserError(ValueError):
    """Erreur à montrer telle quelle : elle dit quoi corriger."""


def documents_folder() -> Path:
    """Dossier des études, dans Documents. ``PLAN_EXPERIENCE_DOSSIER`` le remplace."""
    chosen = os.environ.get("PLAN_EXPERIENCE_DOSSIER")
    if chosen:
        return Path(chosen)
    documents = Path.home() / "Documents"
    if os.name == "nt":
        import winreg

        # Documents peut être déplacé, par exemple dans OneDrive.
        try:
            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders",
            ) as key:
                documents = Path(os.path.expandvars(winreg.QueryValueEx(key, "Personal")[0]))
        except OSError:
            pass
    return documents / "Plan d'Expérience"


def write_file(path: Path, content: bytes) -> None:
    """Écrit d'abord à côté puis remplace : une coupure ne laisse jamais un fichier à moitié écrit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def number(value: Any, label: str, required: bool = True) -> float | None:
    """Lit un nombre écrit à la française ou à l'anglaise."""
    if isinstance(value, str):
        value = re.sub(r"[\s\u00a0\u202f]", "", value).replace(",", ".").replace("−", "-")
    if value is None or value == "":
        if required:
            raise UserError(f"{label} : il manque un nombre.")
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise UserError(f"{label} : « {value} » n'est pas un nombre.") from None
    if not math.isfinite(result):
        raise UserError(f"{label} : « {value} » n'est pas un nombre.")
    return result


def blank_factor() -> dict[str, Any]:
    return {
        "name": "", "unit": "", "kind": "quantitative", "low": None, "high": None, "levels": [], "hard": False,
    }  # fmt: skip


def blank_response() -> dict[str, Any]:
    return {
        "name": "", "unit": "", "goal": "minimize", "limit": None, "target": None, "tolerance": None,
        # Au moins cette valeur, quand on demande seulement de respecter une limite.
        "floor": None,
        # Plus petit écart qui compte pour l'utilisateur. Facultatif.
        "useful": None,
    }  # fmt: skip


def blank_study() -> dict[str, Any]:
    return {
        "format": FORMAT,
        "name": "",
        "purpose": "",
        "context": {},
        "source": None,
        # Cas d'usage choisi au départ : d'où viennent les plages proposées, et leurs limites.
        "case": None,
        "factors": [blank_factor(), blank_factor()],
        "responses": [blank_response()],
        "needs": {
            "goal": "regler",
            "maximum_runs": 20,
            "extremes_risky": False,
            "simulation": False,
            "minutes": None,
        },
        "plan": None,
        "runs": [],
        "simplified": {},
        "confirmation": None,
    }


def _clean_text(value: Any, length: int = 120) -> str:
    return " ".join(str(value or "").split())[:length]


def clean_description(study: dict[str, Any], sent: dict[str, Any]) -> dict[str, Any]:
    """Recopie la description envoyée par l'écran. Les cases vides sont permises ici."""
    result = copy.deepcopy(study)
    result["name"] = _clean_text(sent.get("name", study["name"]))
    result["purpose"] = _clean_text(sent.get("purpose", study["purpose"]), 300)
    if "factors" in sent:
        result["factors"] = []
        for position, item in enumerate(sent["factors"][:12], start=1):
            label = _clean_text(item.get("name")) or f"Réglage {position}"
            kind = "categorical" if item.get("kind") == "categorical" else "quantitative"
            levels = item.get("levels") or []
            if isinstance(levels, str):
                levels = re.split(r"[;,\n]", levels)
            result["factors"].append(
                {
                    "name": _clean_text(item.get("name")),
                    "unit": _clean_text(item.get("unit"), 20),
                    "kind": kind,
                    "low": number(item.get("low"), f"{label}, minimum", False) if kind != "categorical" else None,
                    "high": number(item.get("high"), f"{label}, maximum", False) if kind != "categorical" else None,
                    "levels": [text for text in map(_clean_text, levels) if text] if kind == "categorical" else [],
                    "hard": bool(item.get("hard")),
                }
            )
    if "responses" in sent:
        result["responses"] = []
        for position, item in enumerate(sent["responses"][:6], start=1):
            label = _clean_text(item.get("name")) or f"Mesure {position}"
            goal = item.get("goal") if item.get("goal") in {"minimize", "maximize", "target", "limit"} else "minimize"
            result["responses"].append(
                {
                    "name": _clean_text(item.get("name")),
                    "unit": _clean_text(item.get("unit"), 20),
                    "goal": goal,
                    "limit": number(item.get("limit"), f"{label}, limite", False) if goal != "target" else None,
                    "floor": number(item.get("floor"), f"{label}, au moins", False) if goal == "limit" else None,
                    "target": number(item.get("target"), f"{label}, valeur visée", False)
                    if goal == "target"
                    else None,
                    "tolerance": number(item.get("tolerance"), f"{label}, tolérance", False)
                    if goal == "target"
                    else None,
                    "useful": number(item.get("useful"), f"{label}, écart qui compte", False),
                }
            )
    if "needs" in sent:
        needs = sent["needs"]
        goal = needs.get("goal")
        maximum = number(needs.get("maximum_runs"), "Nombre d'essais au maximum", False)
        minutes = number(needs.get("minutes"), "Durée d'un essai", False)
        result["needs"] = {
            "goal": goal if goal in {"comprendre", "regler", "robustesse"} else "regler",
            "maximum_runs": int(maximum) if maximum and maximum >= 4 else None,
            "extremes_risky": bool(needs.get("extremes_risky")),
            "simulation": bool(needs.get("simulation")),
            "minutes": minutes if minutes and minutes > 0 else None,
        }
    return result


def missing_items(study: dict[str, Any]) -> list[dict[str, str]]:
    """Ce qui manque avant de choisir un plan, avec la case concernée."""
    problems = []

    def add(field: str, text: str) -> None:
        problems.append({"field": field, "text": text})

    if not study["name"]:
        add("name", "Donnez un nom à l'étude.")
    seen: set[str] = set()
    for index, factor in enumerate(study["factors"]):
        label = f"« {factor['name']} »" if factor["name"] else f"Réglage {index + 1}"
        if not factor["name"]:
            add(f"factors.{index}.name", f"{label} : donnez son nom.")
        elif factor["name"].casefold() in seen:
            add(f"factors.{index}.name", f"{label} : ce nom est déjà pris.")
        seen.add(factor["name"].casefold())
        if factor["kind"] == "categorical":
            if len(set(factor["levels"])) < 2:
                add(f"factors.{index}.levels", f"{label} : donnez au moins deux choix différents.")
        elif factor["low"] is None or factor["high"] is None:
            field = "low" if factor["low"] is None else "high"
            add(f"factors.{index}.{field}", f"{label} : donnez le minimum et le maximum.")
        elif factor["low"] >= factor["high"]:
            add(f"factors.{index}.low", f"{label} : le minimum doit être plus petit que le maximum.")
    for index, response in enumerate(study["responses"]):
        label = f"« {response['name']} »" if response["name"] else f"Mesure {index + 1}"
        if not response["name"]:
            add(f"responses.{index}.name", f"{label} : donnez son nom.")
        elif response["name"].casefold() in seen:
            add(f"responses.{index}.name", f"{label} : ce nom est déjà pris.")
        seen.add(response["name"].casefold())
        if response["goal"] == "target":
            if response["target"] is None:
                add(f"responses.{index}.target", f"{label} : donnez la valeur visée.")
            if not response["tolerance"] or response["tolerance"] <= 0:
                add(f"responses.{index}.tolerance", f"{label} : donnez une tolérance plus grande que 0.")
        if response["goal"] == "limit":
            low, high = response.get("floor"), response["limit"]
            if low is None and high is None:
                add(f"responses.{index}.limit", f"{label} : donnez la limite à respecter.")
            elif low is not None and high is not None and low >= high:
                add(f"responses.{index}.floor", f"{label} : « au moins » doit être plus petit que « au plus ».")
        if response.get("useful") is not None and response["useful"] <= 0:
            add(f"responses.{index}.useful", f"{label} : l'écart qui compte doit être plus grand que 0.")
    if not study["factors"]:
        add("factors", "Ajoutez au moins un réglage.")
    if not study["responses"]:
        add("responses", "Ajoutez au moins une mesure.")
    return problems


def specs(study: dict[str, Any]) -> list[FactorSpec]:
    result = []
    for factor in study["factors"]:
        if factor["kind"] == "categorical":
            levels = list(dict.fromkeys(factor["levels"]))
            result.append(
                FactorSpec(
                    factor["name"], kind="categorical", low=levels[0], high=levels[-1], levels=levels,
                    hard_to_change=factor["hard"],
                )  # fmt: skip
            )
        else:
            result.append(
                FactorSpec(
                    factor["name"], low=factor["low"], high=factor["high"], unit=factor["unit"],
                    hard_to_change=factor["hard"],
                )  # fmt: skip
            )
    return result


def advice_for(study: dict[str, Any]) -> PlanAdvice:
    needs = study["needs"]
    try:
        return advise_plan(
            specs(study),
            StudyNeeds(
                goal=needs["goal"],
                maximum_runs=needs["maximum_runs"],
                extremes_risky=needs["extremes_risky"],
                simulation=needs["simulation"],
            ),
        )
    except ValueError as error:
        # Le conseil explique lui-même ce qui ne va pas.
        raise UserError(str(error)) from error


def _plain(value: Any) -> Any:
    """Valeur utilisable dans un fichier JSON."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


plain = _plain


def apply_option(study: dict[str, Any], option: PlanOption) -> None:
    """Crée la feuille d'essais du plan choisi, dans l'ordre de réalisation."""
    table = option.design.design.sort_values("RunOrder").reset_index(drop=True)
    names = [factor["name"] for factor in study["factors"]]
    study["plan"] = {
        "title": option.title,
        "reason": option.reason,
        "metadata": _plain(option.design.metadata),
    }
    study["runs"] = [
        {
            "std": int(row["StdOrder"]),
            "block": int(row["Block"]),
            "plot": int(row["WholePlot"]) if "WholePlot" in table else None,
            "settings": [_plain(row[name]) for name in names],
            "values": [None] * len(study["responses"]),
            "skipped": False,
            "note": "",
        }
        for _, row in table.iterrows()
    ]
    study["simplified"] = {}
    study["confirmation"] = None


def is_done(run: dict[str, Any]) -> bool:
    """Un essai est traité s'il est mesuré, ou si l'utilisateur a dit qu'il ne le sera pas."""
    return bool(run.get("skipped")) or all(value is not None for value in run["values"])


def match_values(study: dict[str, Any], old: dict[str, Any]) -> bool:
    """Garde chaque mesure avec sa colonne quand la liste des mesures change. Vrai si une colonne est perdue."""
    names = [item["name"] for item in old["responses"]]
    places = [names.index(item["name"]) if item["name"] in names else None for item in study["responses"]]
    lost = any(
        run["values"][place] is not None
        for run in old["runs"]
        for place in range(len(names))
        if place not in places
    )
    for run in study["runs"]:
        run["values"] = [None if place is None else run["values"][place] for place in places]
        if None in places:
            run["skipped"] = False
    return lost


def has_measurements(study: dict[str, Any]) -> bool:
    return any(value is not None for run in study["runs"] for value in run["values"])


def runs_table(study: dict[str, Any]) -> pd.DataFrame:
    """Feuille d'essais sous la forme attendue par le moteur."""
    rows = []
    for order, run in enumerate(study["runs"], start=1):
        row: dict[str, Any] = {"StdOrder": run["std"], "RunOrder": order, "Block": run["block"]}
        if run.get("plot") is not None:
            row["WholePlot"] = run["plot"]
        row.update(zip([factor["name"] for factor in study["factors"]], run["settings"]))
        row.update(zip([response["name"] for response in study["responses"]], run["values"]))
        row[OBSERVATION_COLUMN] = run["note"]
        rows.append(row)
    table = pd.DataFrame(rows)
    for response in study["responses"]:
        if response["name"] in table:
            table[response["name"]] = pd.to_numeric(table[response["name"]])
    return table


def unusual_value(study: dict[str, Any], index: int, position: int, value: float) -> str | None:
    """Avertit d'une saisie très loin des autres, souvent une virgule oubliée."""
    others = [
        run["values"][position]
        for place, run in enumerate(study["runs"])
        if place != index and run["values"][position] is not None
    ]
    if len(others) < 5:
        return None
    low, high = min(others), max(others)
    margin = 0.75 * (high - low)
    if low - margin <= value <= high + margin:
        return None
    name = study["responses"][position]["name"]
    return (
        f"{name} : {french(value)} est loin des autres mesures ({french(low)} à {french(high)}). "
        "Vérifiez la saisie, ou enregistrez à nouveau pour la garder."
    )


def french(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}g}".replace(".", ",").replace("-", "−")


def import_values(study: dict[str, Any], imported: pd.DataFrame) -> tuple[dict[str, Any], list[dict]]:
    """Reporte un fichier Excel ou CSV sur la feuille d'essais. Renvoie aussi la liste des changements."""
    plan = runs_table(study)
    imported = imported.rename(columns={"Essai": "RunOrder", "Remarque": OBSERVATION_COLUMN})
    # Les colonnes exportées portent l'unité : « Masse (g) ».
    titles = {
        f"{item['name']} ({item['unit']})": item["name"]
        for item in [*study["factors"], *study["responses"]]
        if item["unit"]
    }
    imported = imported.rename(columns=titles)
    names = [response["name"] for response in study["responses"]]
    try:
        merged = merge_imported_results(
            plan, imported, factors=[factor["name"] for factor in study["factors"]], responses=names
        )
    except ValueError as error:
        text = str(error).replace("StdOrder ou RunOrder", "Essai")
        raise UserError(text.replace("RunOrder", "Essai")) from None
    result = copy.deepcopy(study)
    changes = []
    for index, run in enumerate(result["runs"]):
        for position, name in enumerate(names):
            value = merged.loc[index, name]
            value = None if pd.isna(value) else float(value)
            before = run["values"][position]
            # Excel garde quinze chiffres : la même mesure peut revenir avec un écart infime.
            if value is not None and before is not None and math.isclose(value, before, rel_tol=1e-12):
                continue
            if value != before:
                changes.append(
                    {"run": index + 1, "name": name, "before": before, "after": value}
                )
                run["values"][position] = value
        if all(value is not None for value in run["values"]):
            run["skipped"] = False
        note = merged.loc[index, OBSERVATION_COLUMN]
        run["note"] = "" if pd.isna(note) else str(note)
    return result, changes


def example_study(measured: bool) -> dict[str, Any]:
    """Étude publiée, avec ou sans ses mesures."""
    data = json.loads((EXAMPLES / "protege_tibia.json").read_text(encoding="utf-8"))
    rows = data.pop("runs")
    study = {**blank_study(), **data}
    if not measured:
        return study
    advice = advice_for(study)
    apply_option(study, advice.best)
    known = {tuple(run["settings"]): run["std"] for run in study["runs"]}
    size = len(study["factors"])
    # L'ordre publié est l'ordre réel des essais.
    study["runs"] = [
        {
            "std": known[tuple(map(float, row[:size]))],
            "block": 1,
            "plot": None,
            "settings": [float(value) for value in row[:size]],
            "values": row[size:],
            "note": "",
        }
        for row in rows
    ]
    for order, run in enumerate(sorted(study["runs"], key=lambda item: item["std"]), start=1):
        run["std"] = order
    study["plan"]["metadata"]["randomized"] = True
    return study


def use_cases() -> list[dict[str, Any]]:
    """Cas d'usage tirés d'études publiées."""
    return json.loads((EXAMPLES / "cas_usage.json").read_text(encoding="utf-8"))


def case_study(identifier: str) -> dict[str, Any]:
    """Étude à compléter, remplie avec les réglages et les mesures du cas d'usage."""
    case = next((item for item in use_cases() if item["id"] == identifier), None)
    if case is None:
        raise UserError("Ce cas d'usage n'existe pas.")
    study = blank_study()
    study["name"] = f"{case['domain']} : {case['title'][0].lower()}{case['title'][1:]}"
    study["case"] = {key: case[key] for key in ("domain", "caution", "source", "url")}
    study["needs"] |= {key: case[key] for key in ("goal", "maximum_runs", "extremes_risky", "simulation") if key in case}
    study["factors"] = []
    for name, unit, *values in case["factors"]:
        factor = {**blank_factor(), "name": name, "unit": unit}
        if len(values) == 1:
            factor |= {"kind": "categorical", "levels": values[0]}
        else:
            factor |= {"low": values[0], "high": values[1]}
        study["factors"].append(factor)
    study["responses"] = [
        {**blank_response(), "name": name, "unit": unit, "goal": goal} for name, unit, goal in case["responses"]
    ]
    return study


def design_of(study: dict[str, Any]) -> DesignResult:
    table = runs_table(study)
    return DesignResult(table, table, study["plan"]["metadata"])


def safe_name(title: str) -> str:
    """Nom de fichier accepté par Windows."""
    name = " ".join(re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", title).split())[:60].strip(" .")
    return f"Étude {name}" if re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", name) else name or "Étude"


def _check_shape(study: dict[str, Any]) -> None:
    """Refuse un fichier dont les parties ne vont pas ensemble."""
    for factor in study["factors"]:
        _ = [factor[key] for key in blank_factor()]
    for response in study["responses"]:
        # Ajoutés après la première version : une étude plus ancienne ne les a pas.
        response.setdefault("useful", None)
        response.setdefault("floor", None)
        _ = [response[key] for key in blank_response()]
    if study["runs"] and not study["plan"]["metadata"]:
        raise ValueError("Plan absent")
    for run in study["runs"]:
        if len(run["settings"]) != len(study["factors"]) or len(run["values"]) != len(study["responses"]):
            raise ValueError("Essai incomplet")
        if any(value is not None and not isinstance(value, (int, float)) for value in run["values"]):
            raise ValueError("Mesure illisible")


class Library:
    """Études enregistrées, une par fichier."""

    def __init__(self, folder: Path | None = None) -> None:
        self.folder = folder or documents_folder()

    @property
    def studies(self) -> Path:
        return self.folder / "Études"

    def path(self, name: str) -> Path:
        """Refuse tout nom qui sortirait du dossier des études."""
        if Path(name).name != name or not name.endswith(EXTENSION):
            raise UserError("Cette étude est introuvable.")
        return self.studies / name

    def new_name(self, title: str) -> str:
        base = safe_name(title)
        name, count = base, 2
        while (self.studies / f"{name}{EXTENSION}").exists():
            name, count = f"{base} ({count})", count + 1
        return f"{name}{EXTENSION}"

    def rename(self, name: str, title: str) -> str:
        """Le fichier suit le nom de l'étude. En cas d'échec, l'ancien nom reste valable."""
        if self.path(name).stem.removesuffix(".etude") == safe_name(title):
            return name
        new = self.new_name(title)
        try:
            self.path(name).rename(self.path(new))
        except OSError:
            return name
        return new

    def save(self, name: str, study: dict[str, Any]) -> None:
        try:
            write_file(self.path(name), json.dumps(study, ensure_ascii=False, indent=1).encode("utf-8"))
        except OSError as error:
            raise UserError(
                f"Enregistrement impossible dans {self.studies} ({error.strerror}). "
                "Vérifiez que le disque n'est pas plein et que le dossier est accessible."
            ) from error

    def load(self, name: str) -> dict[str, Any]:
        try:
            study = json.loads(self.path(name).read_text(encoding="utf-8"))
            if int(study["format"]) > FORMAT:
                raise UserError("Cette étude vient d'une version plus récente du logiciel.")
            study = {**blank_study(), **study}
            _check_shape(study)
            return study
        except UserError:
            raise
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise UserError(f"Le fichier de cette étude est illisible : {self.path(name)}") from error

    def listing(self) -> list[dict[str, Any]]:
        items = []
        for path in self.studies.glob(f"*{EXTENSION}"):
            try:
                study = self.load(path.name)
                changed = path.stat().st_mtime
                done = sum(map(is_done, study["runs"]))
                items.append(
                    {
                        "file": path.name,
                        "name": study["name"] or "Étude sans nom",
                        "purpose": study["purpose"],
                        "done": done,
                        "total": len(study["runs"]),
                        "changed": changed,
                        "date": datetime.fromtimestamp(changed).strftime("%d/%m/%Y"),
                    }
                )
            except (UserError, OSError):
                # Une étude abîmée reste visible : sinon elle semblerait avoir disparu.
                items.append({"file": path.name, "name": path.name.removesuffix(EXTENSION), "damaged": True})
        return sorted(items, key=lambda item: -item.get("changed", 0))
