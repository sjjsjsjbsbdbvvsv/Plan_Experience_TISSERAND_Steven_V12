"""Fichiers à partager : feuille d'essais Excel et rapport PDF."""

from __future__ import annotations

import io
import math
from typing import Any

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from doe import ResponseGoal
from doe.reporting import build_pdf_report
from doe.storage import OBSERVATION_COLUMN

from .dossier import write_story
from .resultats import has_limit

NAVY, ORANGE, SOFT, LINE = "13204A", "FF7A1A", "F2F6FD", "D3DCEC"


def title_with_unit(item: dict[str, Any]) -> str:
    return f"{item['name']} ({item['unit']})" if item["unit"] else item["name"]


def _safe(value: Any) -> Any:
    """Un texte qui commence par = deviendrait une formule dans Excel."""
    if isinstance(value, str) and value[:1] in {"=", "+", "@"}:
        return "'" + value
    return value


def excel_file(study: dict[str, Any]) -> bytes:
    """Feuille d'essais à imprimer ou à remplir, réimportable telle quelle."""
    book = Workbook()
    sheet = book.active
    sheet.title = "Essais"
    factors, responses = study["factors"], study["responses"]
    header = ["Essai", *map(title_with_unit, factors), *map(title_with_unit, responses), "Remarque"]
    sheet.append([_safe(text) for text in header])
    for order, run in enumerate(study["runs"], start=1):
        sheet.append([_safe(value) for value in [order, *run["settings"], *run["values"], run["note"]]])
    thin = Side(style="thin", color=LINE)
    first_measure = 2 + len(factors)
    for row in sheet.iter_rows():
        for cell in row:
            cell.font = Font(name="Arial", size=11)
            cell.border = Border(bottom=thin)
            if cell.row == 1:
                cell.font = Font(name="Arial", size=11, bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor=NAVY)
                cell.alignment = Alignment(wrap_text=True, vertical="center")
            elif first_measure <= cell.column < first_measure + len(responses):
                cell.fill = PatternFill("solid", fgColor="FFF3E6")
    for index, text in enumerate(header, start=1):
        sheet.column_dimensions[get_column_letter(index)].width = max(10, min(28, len(text) + 3))
    sheet.column_dimensions[get_column_letter(len(header))].width = 40
    sheet.row_dimensions[1].height = 34
    sheet.freeze_panes = "B2"
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth, sheet.page_setup.fitToHeight = 1, 0
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.print_title_rows = "1:1"

    guide = book.create_sheet("Mode d'emploi")
    guide.column_dimensions["A"].width = 100
    for text in [
        study["name"],
        "Faites les essais dans l'ordre de la feuille « Essais ».",
        "Remplissez seulement les cases orange et la colonne « Remarque ».",
        "Dans le logiciel, ouvrez « Essais » puis « Importer un fichier » pour récupérer ces mesures.",
        "Une ligne d'exemple : essai 1, les réglages déjà indiqués, puis la mesure lue, par exemple 0,62.",
    ]:
        guide.append([_safe(text)])
    for row in guide.iter_rows():
        row[0].font = Font(name="Arial", size=11, bold=row[0].row == 1)
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def pdf_file(study: dict[str, Any], analysis: Any) -> bytes:
    """Rapport complet : le contexte, le plan, les essais, l'analyse et la conclusion."""
    best = analysis.best()
    row = dict(best["settings"])
    row |= {f"Prediction_{item['response']}": item["mean"] for item in best["predictions"]}
    kept = study.get("confirmation") or {}
    story = write_story(study, analysis)
    names = [item["name"] for item in [*study["factors"], *study["responses"]]]
    table = analysis.table.rename(columns={"RunOrder": "Essai"})
    notes_column = [OBSERVATION_COLUMN] if table[OBSERVATION_COLUMN].astype(str).str.strip().any() else []
    return build_pdf_report(
        project_name=study["name"] or "Étude sans nom",
        design=table[["Essai", *names, *notes_column]],
        models=analysis.models,
        diagnostics=analysis.diagnostics,
        design_metadata={**study["plan"]["metadata"], "name": study["plan"]["title"]},
        optimization=pd.DataFrame([row]),
        confirmation=analysis.confirmations(kept),
        conclusions=analysis.conclusions,
        goals=[_shown_goal(item) for item in study["responses"] if has_limit(item)],
        units={item["name"]: item["unit"] for item in study["responses"]},
        summary=story.summary,
        opening=story.opening,
        closing=story.closing,
    )


def _shown_goal(response: dict[str, Any]) -> ResponseGoal:
    """La limite ou la cible donnée par l'utilisateur, telle quelle."""
    if response["goal"] == "limit":
        low, high = response.get("floor"), response["limit"]
        return ResponseGoal(
            response["name"],
            "range",
            -math.inf if low is None else low,
            math.nan,
            math.inf if high is None else high,
        )
    value = response["target"] if response["goal"] == "target" else response["limit"]
    margin = response["tolerance"] if response["goal"] == "target" else 0.0
    return ResponseGoal(response["name"], response["goal"], value - margin, value, value + margin)
