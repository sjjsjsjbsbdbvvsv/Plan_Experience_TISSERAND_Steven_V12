"""Fichiers à partager : feuille d'essais Excel et rapport PDF."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any
from xml.sax.saxutils import escape

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .etude import french

NAVY, ORANGE, SOFT, LINE = "13204A", "FF7A1A", "F2F6FD", "D3DCEC"
GOALS = {"minimize": "le plus petit possible", "maximize": "le plus grand possible"}


def title_with_unit(item: dict[str, Any]) -> str:
    return f"{item['name']} ({item['unit']})" if item["unit"] else item["name"]


def wish(response: dict[str, Any]) -> str:
    if response["goal"] == "target":
        return f"{french(response['target'])} ± {french(response['tolerance'])} {response['unit']}".strip()
    if response["limit"] is None:
        return GOALS[response["goal"]]
    word = "au plus" if response["goal"] == "minimize" else "au moins"
    return f"{word} {french(response['limit'])} {response['unit']}".strip()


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


def _style(name: str, size: float, **options: Any) -> ParagraphStyle:
    options = {"fontName": "Helvetica", "leading": size * 1.35, "textColor": colors.HexColor("#131A33"), **options}
    return ParagraphStyle(name, fontSize=size, **options)


BODY = _style("corps", 10)
SMALL = _style("petit", 8.5, textColor=colors.HexColor("#4A5573"))
TITLE = _style("titre", 22, fontName="Helvetica-Bold", textColor=colors.HexColor(f"#{NAVY}"))
HEAD = _style(
    "partie", 14, fontName="Helvetica-Bold", textColor=colors.HexColor(f"#{NAVY}"), spaceBefore=12, spaceAfter=5,
    keepWithNext=1,
)
CELL = _style("case", 8.5)
CELL_HEAD = _style("entete", 8.5, fontName="Helvetica-Bold", textColor=colors.white)


def _text(value: str, style: ParagraphStyle = BODY) -> Paragraph:
    # Les polices standard du PDF n'ont ni le signe moins ni l'espace fine.
    value = str(value).replace("−", "-").replace("\u202f", " ")
    return Paragraph(escape(value), style)


def _table(rows: list[list[str]], widths: list[float]) -> Table:
    cells = [[_text(cell, CELL_HEAD if index == 0 else CELL) for cell in row] for index, row in enumerate(rows)]
    table = Table(cells, colWidths=widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(f"#{NAVY}")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(f"#{SOFT}")]),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(f"#{LINE}")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def _p(value: float | None) -> str:
    if value is None:
        return ""
    return "< 0,001" if value < 0.001 else f"{value:.3f}".replace(".", ",")


def _n(value: float | None, digits: int = 4) -> str:
    return "" if value is None else french(value, digits)


def _percent(value: float | None) -> str:
    if value is None:
        return "non calculable"
    return "aucune" if value <= 0 else f"{100 * value:.1f} %".replace(".", ",")


def _picture(content: bytes | None, width: float, highest: float) -> list[Any]:
    if not content:
        return []
    try:
        across, down = ImageReader(io.BytesIO(content)).getSize()
    except Exception:  # Une image absente ne doit pas empêcher le rapport.
        return []
    scale = min(width / across, highest / down)
    return [Image(io.BytesIO(content), across * scale, down * scale), Spacer(1, 4)]


def pdf_file(study: dict[str, Any], analysis: Any, images: dict[str, bytes]) -> bytes:
    """Rapport dans l'ordre de l'analyse : de l'ANOVA à la prédiction."""
    buffer = io.BytesIO()
    margin = 16 * mm
    width = A4[0] - 2 * margin
    document = SimpleDocTemplate(
        buffer, pagesize=A4, leftMargin=margin, rightMargin=margin, topMargin=margin, bottomMargin=margin,
        title=f"Rapport : {study['name']}", author="Plan d'Expérience",
    )  # fmt: skip
    story: list[Any] = [_text(study["name"], TITLE), Spacer(1, 3)]
    if study["purpose"]:
        story.append(_text(study["purpose"]))
    story.append(_text(f"Rapport du {datetime.now():%d/%m/%Y}. {len(study['runs'])} essais, plan {study['plan']['title']}.", SMALL))
    if study["source"]:
        story.append(_text(f"Mesures publiées : {study['source']['text']}. {study['source']['url']}", SMALL))

    best = analysis.best()
    story.append(_text("L'essentiel", HEAD))
    units = {factor["name"]: factor["unit"] for factor in study["factors"]}

    def setting(name: str, value: Any) -> str:
        shown = value if isinstance(value, str) else french(value)
        return f"{shown} {units[name]}".strip()

    listed = ", ".join(f"{name} : {setting(name, value)}" for name, value in best["settings"].items())
    story.append(
        _text(
            f"Réglage conseillé : {listed}."
            if best["reachable"]
            else f"Aucun réglage essayé ne tient toutes les limites. Le plus proche : {listed}."
        )
    )
    rows = [["Mesure", "Souhait", "Prévision", "Une pièce, entre", "État"]]
    for response, item in zip(study["responses"], best["predictions"]):
        between = "non calculable" if item["low"] is None else f"{_n(item['low'])} et {_n(item['high'])}"
        rows.append([title_with_unit(response), wish(response), _n(item["mean"]), between, item["status"]])
    story += [Spacer(1, 5), _table(rows, [width * part for part in (0.27, 0.23, 0.14, 0.21, 0.15)])]

    for index, response in enumerate(study["responses"]):
        report = analysis.report(response["name"])
        summary, anova = report["summary"], report["anova"]
        if index:
            story.append(PageBreak())
        story.append(_text(f"{title_with_unit(response)}", _style("mesure", 17, parent=TITLE, fontName="Helvetica-Bold", textColor=colors.HexColor("#96400A"), spaceBefore=16)))
        story.append(_text(f"{summary['confidence']}. " + " ".join(summary["reasons"])))
        story.append(_text("1. ANOVA : quels effets sont prouvés ?", HEAD))
        rows = [["Source", "Somme des carrés", "DDL", "F", "p", "Lecture"]]
        rows += [
            [row["source"], _n(row["ss"]), _n(row["df"]), _n(row["f"]), _p(row["p"]), row["verdict"]]
            for row in anova["rows"]
        ]
        story.append(_table(rows, [width * part for part in (0.36, 0.16, 0.07, 0.11, 0.11, 0.19)]))
        story.append(_text("2. Qualité : peut-on croire le modèle ?", HEAD))
        story.append(
            _text(
                f"R² : {_percent(anova['r2'])}. R² ajusté : {_percent(anova['r2_adjusted'])}. "
                f"R² prédit : {_percent(anova['r2_predicted'])}.",
                SMALL,
            )
        )
        story += [_text(f"• {text}") for text in report["check"]["messages"]]
        story += _picture(images.get(f"{index}.observed"), width * 0.8, 95 * mm)
        story.append(_text("3. Effets : ce qui compte et de combien", HEAD))
        story += [_text(f"• {text}") for text in [*summary["findings"]]]
        if summary["not_seen"]:
            story.append(_text(f"• Sans effet visible : {', '.join(summary['not_seen'])}."))
        story += _picture(images.get(f"{index}.pareto"), width, 85 * mm)
        story += _picture(images.get(f"{index}.main"), width, 80 * mm)
        if report["interactions"]:
            story.append(_text("4. Interactions : quels réglages agissent ensemble ?", HEAD))
            story += [_text(f"• {pair['status']}. {pair['message']}") for pair in report["interactions"]]
        surface = _picture(images.get(f"{index}.contour"), width * 0.85, 100 * mm)
        if surface:
            story.append(KeepTogether([_text("5. Surface autour du réglage conseillé", HEAD), *surface]))

    confirmation = study.get("confirmation") or {}
    if any(value is not None for values in confirmation.values() for value in values):
        story.append(_text("Essais de confirmation", HEAD))
        for item in analysis.confirm(best["settings"], confirmation):
            if "observed" in item:
                story.append(
                    _text(
                        f"• {item['response']} : moyenne de {item['count']} essais {_n(item['observed'])} "
                        f"{item['unit']}, attendue entre {_n(item['low'])} et {_n(item['high'])}. {item['message']}"
                    )
                )

    story.append(_text("Les essais", HEAD))
    names = [title_with_unit(item) for item in [*study["factors"], *study["responses"]]]
    rows = [["Essai", *names, "Remarque"]]
    for order, run in enumerate(study["runs"], start=1):
        values = [value if isinstance(value, str) else _n(value, 6) for value in [*run["settings"], *run["values"]]]
        rows.append([str(order), *values, run["note"]])
    part = width * 0.74 / len(names)
    story.append(_table(rows, [width * 0.08, *[part] * len(names), width * 0.18]))
    document.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buffer.getvalue()


def _footer(canvas: Any, document: Any) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#4A5573"))
    canvas.drawRightString(A4[0] - 16 * mm, 9 * mm, f"Page {document.page}")
    canvas.drawString(16 * mm, 9 * mm, "Plan d'Expérience")
    canvas.restoreState()
