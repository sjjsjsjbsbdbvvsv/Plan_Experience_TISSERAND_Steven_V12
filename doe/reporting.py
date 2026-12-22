from __future__ import annotations

import io
from datetime import datetime
from typing import Iterable

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .diagnostics import DiagnosticResult
from .modeling import DOEModelResult


def dataframe_to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            safe_name = name[:31].replace("/", "-")
            frame.to_excel(writer, sheet_name=safe_name, index=False)
    buffer.seek(0)
    return buffer.read()


def _table_from_dataframe(frame: pd.DataFrame, max_rows: int = 40) -> Table:
    if frame is None or frame.empty:
        frame = pd.DataFrame({"Information": ["Non disponible"]})
    shown = frame.head(max_rows).copy()
    shown = shown.map(lambda value: f"{value:.5g}" if isinstance(value, float) else str(value))
    data = [shown.columns.tolist()] + shown.values.tolist()
    table = Table(data, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9EEF5")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ]
        )
    )
    return table


def build_pdf_report(
    *,
    project_name: str,
    design: pd.DataFrame,
    models: dict[str, DOEModelResult],
    diagnostics: dict[str, DiagnosticResult],
    design_metadata: dict,
    recommendations: Iterable[str] = (),
    optimization: pd.DataFrame | None = None,
    confirmation: dict | None = None,
) -> bytes:
    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=1.2 * cm,
        leftMargin=1.2 * cm,
        topMargin=1.2 * cm,
        bottomMargin=1.2 * cm,
    )
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=18, spaceAfter=10
    )
    heading = ParagraphStyle(
        "ReportHeading", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12, spaceBefore=8
    )
    body = ParagraphStyle("ReportBody", parent=styles["BodyText"], fontSize=9, leading=12)
    story = [
        Paragraph(f"Rapport DOE — {project_name}", title),
        Paragraph(f"Généré le {datetime.now().strftime('%d/%m/%Y %H:%M')}", body),
        Spacer(1, 8),
        Paragraph("Synthèse du plan", heading),
        Paragraph(
            f"Type : {design_metadata.get('name', design_metadata.get('plan_type', 'Non renseigné'))}<br/>"
            f"Essais : {len(design)}<br/>"
            f"Randomisation : {'Oui' if design_metadata.get('randomized', False) else 'Non'}<br/>"
            f"Blocs : {design_metadata.get('blocks', 1)}",
            body,
        ),
        Spacer(1, 6),
        _table_from_dataframe(design, max_rows=50),
    ]

    if recommendations:
        story.extend([Spacer(1, 8), Paragraph("Recommandations générales", heading)])
        for message in recommendations:
            story.append(Paragraph(f"• {message}", body))

    if optimization is not None and not optimization.empty:
        story.extend([PageBreak(), Paragraph("Réglage recommandé", title)])
        story.append(_table_from_dataframe(optimization.head(10), max_rows=10))
        story.append(
            Paragraph(
                "Le premier réglage maximise la désirabilité calculée dans le domaine étudié. "
                "Une confirmation expérimentale reste obligatoire.",
                body,
            )
        )
    if confirmation:
        story.append(Paragraph("Résultats de confirmation", heading))
        confirmation_rows = []
        for response, assessment in confirmation.items():
            confirmation_rows.append(
                {
                    "Réponse": response,
                    "Moyenne mesurée": assessment.observed_mean,
                    "Prévision": assessment.predicted_mean,
                    "Écart": assessment.absolute_error,
                    "Statut": assessment.status,
                }
            )
        story.append(_table_from_dataframe(pd.DataFrame(confirmation_rows)))

    for response, result in models.items():
        diagnostic = diagnostics.get(response)
        story.extend([PageBreak(), Paragraph(f"Analyse de la réponse : {response}", title)])
        if result.warnings:
            story.append(Paragraph("Alertes du modèle", heading))
            for warning in result.warnings:
                story.append(Paragraph(f"• {warning}", body))

        story.append(Paragraph("Indicateurs d'ajustement", heading))
        statistics = pd.DataFrame(
            [{"Indicateur": key, "Valeur": value} for key, value in result.fit_statistics.items()]
        )
        story.append(_table_from_dataframe(statistics))

        story.append(Paragraph("Analyse de variance", heading))
        story.append(_table_from_dataframe(result.anova))

        story.append(Paragraph("Coefficients et effets", heading))
        story.append(_table_from_dataframe(result.coefficients))

        story.append(Paragraph("Erreur pure et manque d'ajustement", heading))
        story.append(_table_from_dataframe(result.lack_of_fit))

        if result.curvature.get("available"):
            curvature = pd.DataFrame([result.curvature])
            story.append(Paragraph("Test pratique de courbure", heading))
            story.append(_table_from_dataframe(curvature))

        if diagnostic is not None:
            story.append(Paragraph("Tests des hypothèses", heading))
            story.append(_table_from_dataframe(diagnostic.tests))
            if diagnostic.messages:
                story.append(Paragraph("Interprétation automatique", heading))
                for message in diagnostic.messages:
                    story.append(Paragraph(f"• {message}", body))
            if "Alerte_globale" in diagnostic.influence.columns:
                flagged = diagnostic.influence[diagnostic.influence["Alerte_globale"]]
            else:
                flagged = pd.DataFrame()
            if not flagged.empty:
                story.append(Paragraph("Observations à investiguer", heading))
                story.append(_table_from_dataframe(flagged))

    document.build(story)
    buffer.seek(0)
    return buffer.read()
