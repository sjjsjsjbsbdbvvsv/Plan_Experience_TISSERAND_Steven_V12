"""Exports : dossier Excel et rapport PDF, dans l'ordre de l'analyse, sans dépendre de l'interface."""

from __future__ import annotations

import io
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import (
    CondPageBreak,
    Flowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .conclusions import (
    UNUSABLE,
    Conclusion,
    _visible_terms,
    conclude,
    french_number,
    misses_an_effect,
)
from .confirmation import ConfirmationAssessment
from .diagnostics import DiagnosticResult
from .formatting import measure_text, simulation_words, useful_digits
from .interactions import CLEAR, UNKNOWN, InteractionPair, analyze_interactions
from .modeling import DOEModelResult, _plain_term
from .optimization import ResponseGoal
from .report_charts import (
    factor_unit,
    interaction_chart,
    main_effects_chart,
    middle_setting,
    optimum_chart,
    pareto_chart,
    prediction_chart,
    quality_charts,
    ranked_pairs,
    runs_chart,
    show_level,
    surface_chart,
    varied_factors,
    with_unit,
)
from .report_theme import ReportTheme, printable
from .usefulness import LIKELY_SMALL, TOO_SMALL

MARGIN = 1.6 * cm
WIDTH = A4[0] - 2 * MARGIN
_MOST_ROWS = 200
_NUMBERS_AS_TEXT = {"p", "But atteint", "Prévision"}


def dataframe_to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            safe_name = name[:31].replace("/", "-")
            frame.to_excel(writer, sheet_name=safe_name, index=False)
    buffer.seek(0)
    return buffer.read()


@dataclass(slots=True)
class Chapter:
    """Un chapitre du récit, autour de l'analyse : des données simples, sans mise en page."""

    id: str
    title: str
    lead: str = ""
    paragraphs: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    facts: list[tuple[str, str]] = field(default_factory=list)
    table: list[dict[str, str]] = field(default_factory=list)
    show_runs: bool = False


class _Writer:
    """Fabrique les paragraphes et tableaux du rapport avec le style du thème."""

    def __init__(self, theme: ReportTheme) -> None:
        self.theme = theme
        # Vrai pendant l'écriture de l'analyse d'une simulation. Les mots de l'utilisateur ne changent jamais.
        self.simulated = False
        base = ParagraphStyle(
            "Texte",
            fontName=theme.font,
            fontSize=9,
            leading=12.5,
            textColor=colors.HexColor(theme.ink),
            spaceAfter=4,
        )
        soft = colors.HexColor(theme.ink_soft)
        self.styles = {
            "text": base,
            "answer": ParagraphStyle("Reponse", parent=base, fontName=theme.bold, fontSize=10, leading=14),
            "hint": ParagraphStyle("Lecture", parent=base, fontSize=8, leading=11, textColor=soft),
            "response": ParagraphStyle(
                "ReponseEtudiee",
                parent=base,
                fontName=theme.bold,
                fontSize=15,
                leading=19,
                spaceBefore=12,
                spaceAfter=6,
            ),
            "step": ParagraphStyle(
                "Etape",
                parent=base,
                fontName=theme.bold,
                fontSize=12.5,
                leading=16,
                spaceBefore=12,
                spaceAfter=5,
                textColor=colors.HexColor(theme.primary),
            ),
            "detail": ParagraphStyle(
                "Detail", parent=base, fontName=theme.bold, spaceBefore=6, spaceAfter=3, keepWithNext=1
            ),
        }

    def say(self, text: str, style: str = "text") -> Paragraph:
        text = simulation_words(text) if self.simulated else text
        return Paragraph(escape(printable(text)), self.styles[style])

    def bullets(self, texts: Iterable[str]) -> list[Paragraph]:
        return [self.say(f"• {text}") for text in texts]

    def table(self, frame: pd.DataFrame) -> list[Flowable]:
        """Tableau pleine largeur, dont les colonnes suivent la longueur de leur contenu."""
        theme = self.theme
        if frame.empty:
            return [self.say("Non disponible.", "hint")]
        rows = [[_cell(value) for value in row] for row in frame.head(_MOST_ROWS).itertuples(index=False)]
        if self.simulated:
            rows = [[simulation_words(cell) for cell in row] for row in rows]
        titles = [str(name) for name in frame.columns]
        size = 7.5 if len(titles) <= 9 else 6.5 if len(titles) <= 13 else 5.5
        wanted = []
        for index, title in enumerate(titles):
            cells = [stringWidth(row[index], theme.font, size) for row in rows]
            words = [stringWidth(word, theme.bold, size) for word in title.split()]
            wanted.append(min(max([*cells, *words]), WIDTH * 0.55) + 10)
        scale = WIDTH / sum(wanted)
        numeric = [
            title in _NUMBERS_AS_TEXT or pd.api.types.is_numeric_dtype(frame.dtypes.iloc[index])
            for index, title in enumerate(titles)
        ]
        looks = {
            (bold, right): ParagraphStyle(
                f"Case{bold}{right}",
                fontName=theme.bold if bold else theme.font,
                fontSize=size,
                leading=size * 1.3,
                alignment=2 if right else 0,
                textColor=colors.HexColor(theme.ink),
                splitLongWords=1,
            )
            for bold in (True, False)
            for right in (True, False)
        }
        data = [
            [Paragraph(escape(printable(title)), looks[True, right]) for title, right in zip(titles, numeric)]
        ]
        data += [
            [Paragraph(escape(printable(text)), looks[False, right]) for text, right in zip(row, numeric)]
            for row in rows
        ]
        table = Table(data, colWidths=[scale * value for value in wanted], repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(theme.panel)),
                    ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(theme.grid)),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 2),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        parts: list[Flowable] = [table, Spacer(1, 6)]
        if len(frame) > _MOST_ROWS:
            parts.append(self.say(f"{len(frame) - _MOST_ROWS} lignes non affichées.", "hint"))
        return parts

    def facts(self, facts: Sequence[tuple[str, str]]) -> list[Flowable]:
        """Intitulés à gauche, réponses à droite."""
        if not facts:
            return []
        rows = [[self.say(title), [self.say(line) for line in text.splitlines()]] for title, text in facts]
        table = Table(rows, colWidths=[WIDTH * 0.26, WIDTH * 0.74])
        table.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(self.theme.grid)),
                    ("LEFTPADDING", (0, 0), (0, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                ]
            )
        )
        return [table, Spacer(1, 6)]

    def step(
        self, number: int, title: str, parts: Sequence[Flowable | list[Flowable]], together: int = 3, above: str = ""
    ) -> list[Flowable]:
        """Titre d'étape, gardé sur la même page que les premiers éléments qui le suivent.

        Une liste dans ``parts`` est un bloc à ne pas couper entre deux pages. ``above`` est un titre de
        partie, placé au-dessus de l'étape.
        """
        start: list[Flowable] = [self.say(above, "response")] if above else []
        start.append(self.say(f"{number}. {title}", "step"))
        for part in parts[:together]:
            start += part if isinstance(part, list) else [part]
        rest = [KeepTogether(part) if isinstance(part, list) else part for part in parts[together:]]
        return [KeepTogether(start), *rest]


def _cell(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "Oui" if value else "Non"
    if isinstance(value, (float, np.floating)):
        return french_number(float(value), 5) if np.isfinite(value) else "–"
    return "–" if value is None else str(value)


def _p_text(value: float) -> str:
    if not np.isfinite(value):
        return "–"
    return "< 0,001" if value < 0.001 else f"{value:.3f}".replace(".", ",")


def _percent(share: float) -> str:
    return f"{100 * share:.1f} %".replace(".", ",").replace("-", "−")


def _listed(names: Sequence[str]) -> str:
    names = list(names)
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} et {names[-1]}"


def _setting_text(result: DOEModelResult, setting: dict[str, Any], skip: Sequence[str] = ()) -> str:
    return ", ".join(
        f"{name} = {show_level(setting[name])}\u00a0{factor_unit(result, name)}".strip()
        for name in result.factors
        if name not in skip
    )


def _chapter_parts(write: _Writer, chapter: Chapter, runs: Flowable | None) -> list[Flowable]:
    parts: list[Flowable] = []
    if chapter.lead:
        parts.append(write.say(chapter.lead, "answer"))
    parts += [write.say(line) for text in chapter.paragraphs for line in text.splitlines()]
    parts += write.facts(chapter.facts)
    if chapter.table:
        parts += write.table(pd.DataFrame(chapter.table))
    parts += write.bullets(chapter.bullets)
    if chapter.show_runs and runs is not None:
        parts += [runs, write.say("Chaque point est une mesure, dans l'ordre de réalisation.", "hint")]
    return parts


# --- Étapes 1 à 4 : une réponse à la fois ------------------------------------------------------


def _anova_step(write: _Writer, result: DOEModelResult) -> list[Flowable]:
    parts: list[Flowable] = []
    tested = result.anova.dropna(subset=["p"])
    if result.lenth is not None:
        important = result.lenth.effects.query("Important")["Terme"].str.replace(":", " × ").tolist()
        answer = (
            f"Se détachent du hasard : {_listed(important)}."
            if important
            else "Aucun effet ne se détache du hasard."
        )
        hint = (
            "Sans essai répété, l'ANOVA ne peut pas être calculée. La méthode de Lenth la remplace : elle "
            "estime le hasard à partir des plus petits effets. Ses résultats sont des pistes à confirmer."
        )
    elif result.config.deterministic:
        answer = "Voici le poids de chaque réglage dans le calcul."
        hint = (
            "Une simulation donne toujours la même valeur : il n'y a pas de hasard, donc pas de seuil ni de "
            "valeur p. Les barres se comparent entre elles."
        )
        if result.transform == "log":
            hint += (
                " Ici, chaque réglage multiplie le résultat au lieu de s'y ajouter : le tableau est calculé "
                "sur le logarithme de la réponse."
            )
    elif tested.empty:
        answer = "L'ANOVA ne peut pas être calculée : il y a autant d'inconnues que d'essais."
        hint = "Les barres montrent les effets mesurés, sans pouvoir dire lesquels viennent du hasard."
    else:
        alpha = result.config.alpha
        names = tested.loc[tested["p"] <= alpha, "Source"].astype(str)
        visible = {":".join(_plain_term(term)) for term in _visible_terms(result) or set()}
        terms = {":".join(_plain_term(term)) for term in result.terms}
        # Avec beaucoup d'interactions testées, l'une d'elles dépasse souvent le seuil par hasard.
        weak = [name for name in names if name in terms and name not in visible]
        strong = [name.replace(":", " × ") for name in names if name not in weak]
        answer = (
            f"Ressort{'ent' if len(strong) > 1 else ''} nettement du hasard : {_listed(strong)}."
            if strong
            else "Aucun effet ne ressort nettement du hasard."
        )
        if weak:
            answer += (
                f" À confirmer, car parmi toutes les interactions testées il peut y en avoir une par hasard : "
                f"{_listed([name.replace(':', ' × ') for name in weak])}."
            )
        hint = (
            "Chaque barre compare un effet à la variation normale des mesures. Au-delà du trait rouge, le "
            f"hasard seul irait aussi loin moins de {french_number(100 * alpha)} fois sur 100."
        )
    parts.append(write.say(answer, "answer"))
    parts.append(pareto_chart(result, write.theme, WIDTH))
    parts.append(write.say(hint, "hint"))
    if not result.anova.empty:
        # Un reste d'arrondi comme 4e−30 se lit mieux comme un zéro.
        dust = 1e-12 * result.anova["Somme_carres"].sum()
        table = pd.DataFrame(
            {
                "Source": result.anova["Source"].astype(str).str.replace(":", " × ", regex=False),
                "Somme des carrés": result.anova["Somme_carres"].mask(
                    result.anova["Somme_carres"] < dust, 0.0
                ),
                "DDL": result.anova["DDL"].astype(int),
                "Carré moyen": result.anova["Carre_moyen"].mask(result.anova["Carre_moyen"] < dust, 0.0),
                "F": result.anova["F"].mask(result.anova["Somme_carres"] < dust, 0.0),
                "p": result.anova["p"].map(_p_text),
            }
        )
        if result.config.deterministic:
            table = table.drop(columns=["F", "p"])
        parts.append(write.say("Tableau d'analyse de variance", "detail"))
        parts += write.table(table)
    return parts


def _quality_step(
    write: _Writer,
    result: DOEModelResult,
    diagnostic: DiagnosticResult,
    conclusion: Conclusion | None,
    unit: str,
) -> list[Flowable]:
    figures = result.fit_statistics
    explained, adjusted, predicted = (figures[name] for name in ("R2", "R2_ajuste", "R2_predit"))
    saturated = figures["Modele_sature"] > 0
    if saturated:
        answer = "La qualité du modèle ne peut pas être jugée : il passe forcément par tous les essais."
    elif np.isfinite(predicted) and predicted < 0:
        answer = "Le modèle ne sait pas prévoir un nouvel essai : n'utilisez pas ses prévisions."
    else:
        answer = f"Le modèle explique {_percent(explained)} des écarts entre les essais"
        answer += (
            f" et en prévoit {_percent(predicted)} sur des essais qu'on lui cache."
            if np.isfinite(predicted)
            else "."
        )
    parts: list[Flowable] = [write.say(answer, "answer")]
    if diagnostic.available:
        parts.append(quality_charts(result, diagnostic, write.theme, WIDTH, unit))
    parts.append(
        write.say(
            "Deux questions différentes. Le R² dit si le modèle suit les mesures (premier graphique). La droite "
            "de Henry dit si les écarts restants ressemblent à du hasard ordinaire : les points doivent alors "
            "longer la ligne. Les deux graphiques du bas ne doivent montrer ni forme ni tendance ; un point "
            "orange, au-delà de 2, est à vérifier."
            if diagnostic.available
            else "Les contrôles des écarts, dont la droite de Henry, demandent des essais en plus.",
            "hint",
        )
    )
    if conclusion is not None and conclusion.confidence_reasons:
        parts.append(write.say(f"Confiance : {conclusion.confidence}", "detail"))
        parts += write.bullets(conclusion.confidence_reasons)
    if result.warnings:
        parts.append(write.say("Alertes du modèle", "detail"))
        parts += write.bullets(result.warnings)

    rows: list[tuple[str, str, str]] = []
    if not saturated:
        rows += [
            ("R²", _percent(explained), "Part des écarts entre essais expliquée par le modèle"),
            ("R² ajusté", _percent(adjusted), "Même mesure, corrigée du nombre de termes"),
            (
                "R² prédit",
                _percent(predicted) if np.isfinite(predicted) else "–",
                "Part prévue sur des essais cachés au modèle",
            ),
            ("Erreur habituelle", _cell(figures["Erreur_prevision"]), "Écart sur un calcul caché au modèle")
            if result.config.deterministic
            else ("Écart type des erreurs", _cell(figures["RMSE"]), "Écart habituel entre mesure et modèle"),
        ]
    for line in result.lack_of_fit.itertuples():
        if line.Source == "Manque d'ajustement" and np.isfinite(line.p):
            verdict = "Il manque un effet au modèle" if line.p <= result.config.alpha else "Rien ne manque"
            rows.append(("Manque d'ajustement", f"p {_equal(line.p)}", verdict))
    if result.curvature.get("available"):
        curved = result.curvature["p"] <= result.config.alpha
        verdict = "La réponse est courbe entre les extrêmes" if curved else "Pas de courbure visible"
        rows.append(("Courbure", f"p {_equal(result.curvature['p'])}", verdict))
    if diagnostic.available:
        for line in diagnostic.tests.itertuples():
            has_p = line.p is not None and np.isfinite(line.p)
            value = f"p {_equal(line.p)}" if has_p else _cell(line.Statistique)
            rows.append((line.Test, value, line.Conclusion))
    if rows:
        parts.append(write.say("Contrôles chiffrés", "detail"))
        parts += write.table(pd.DataFrame(rows, columns=["Contrôle", "Résultat", "Ce que cela veut dire"]))
    if "Alerte_globale" in diagnostic.influence:
        flagged = diagnostic.influence[diagnostic.influence["Alerte_globale"]]
        if not flagged.empty:
            table = pd.DataFrame(
                {
                    "Essai": _run_numbers(result, flagged["Observation"]),
                    "Mesuré": flagged["Valeur_observee"],
                    "Calculé": flagged["Valeur_ajustee"],
                    "Écart standardisé": flagged["Residu_standardise"],
                    "Pourquoi": [
                        "Écart inhabituel" if far else "Pèse beaucoup sur le modèle"
                        for far in flagged["Alerte_residu"]
                    ],
                }
            )
            parts.append(write.say("Essais à regarder de près", "detail"))
            parts += write.table(table)
    return parts


def _equal(p: float) -> str:
    text = _p_text(p)
    return text if text.startswith("<") else f"= {text}"


def _effects_step(
    write: _Writer,
    result: DOEModelResult,
    conclusion: Conclusion | None,
    interactions: list[InteractionPair],
    unit: str,
) -> list[Flowable]:
    if conclusion is None:
        return [
            write.say(
                "Dans un mélange, les proportions varient ensemble : lisez le tableau des coefficients."
            )
        ]
    findings = conclusion.findings or ["Rien ne permet de séparer un effet du hasard."]
    parts: list[Flowable | list[Flowable]] = [write.say(findings[0], "answer")]
    parts.append(main_effects_chart(result, conclusion.ranking, write.theme, WIDTH, unit))
    parts.append(
        write.say(
            "Chaque courbe montre la réponse prévue quand un seul réglage change, les autres restant au milieu "
            "de leur plage. Plus elle monte ou descend, plus le réglage compte.",
            "hint",
        )
    )
    parts += write.bullets(findings[1:])
    parts += write.bullets(conclusion.unseen)
    if not interactions:
        return parts

    unknown = [answer for answer in interactions if answer.status == UNKNOWN]
    # Au plus neuf cases : les interactions nettes passent avant les autres.
    drawn = sorted(
        (answer for answer in interactions if answer.lines is not None),
        key=lambda answer: (answer.status != CLEAR, answer.p if np.isfinite(answer.p) else 1.0),
    )[:9]
    title = write.say("Interactions", "detail")
    if conclusion.interactions:
        block: list[Flowable] = [title, *write.bullets(conclusion.interactions)]
    elif drawn:
        block = [title, write.say("Aucune interaction visible entre les facteurs.")]
    else:
        block = [title]
    if drawn:
        block.append(interaction_chart(drawn, result, write.theme, WIDTH, unit))
        hint = "Droites parallèles : les deux réglages agissent chacun de leur côté. "
        hint += "Droites en couleur, écartées ou croisées : l'effet de l'un dépend de l'autre."
        left_out = len(interactions) - len(unknown) - len(drawn)
        if left_out:
            hint += f" Paires sans interaction visible, non dessinées : {left_out}."
        block.append(write.say(hint, "hint"))
    parts.append(block)
    if unknown:
        names = ", ".join(f"{answer.first} × {answer.second}" for answer in unknown)
        parts.append(write.say(f"Impossible à dire avec ce plan : {names}."))
    return parts


def _surface_step(
    write: _Writer,
    result: DOEModelResult,
    conclusion: Conclusion | None,
    best: dict[str, Any] | None,
    unit: str,
) -> list[Flowable]:
    if conclusion is None:
        return [
            write.say(
                "Les surfaces d'un mélange se lisent sur un diagramme triangulaire, absent de ce rapport."
            )
        ]
    if len(set(varied_factors(result)) & set(result.quantitative_factors)) < 2:
        return [write.say("Une surface demande au moins deux réglages chiffrés.")]
    if conclusion.confidence == UNUSABLE or not conclusion.ranking:
        return [
            write.say(
                "Pas de surface : aucun effet n'est démontré, et un dessin montrerait surtout le hasard des mesures."
            )
        ]
    setting = best or middle_setting(result)
    pairs = ranked_pairs(result, conclusion.ranking, setting)
    shown = pairs[:5]
    first, second = shown[0]
    parts: list[Flowable] = [
        write.say(f"{first} et {second} font varier la réponse le plus, ensemble.", "answer")
        if len(pairs) > 1
        else write.say(f"Voici la réponse prévue pour chaque réglage de {first} et {second}.", "answer")
    ]
    parts.append(surface_chart(result, shown, setting, write.theme, WIDTH, best=best, unit=unit))
    hint = "Vue de dessus, une même couleur donne la même réponse. "
    hint += "Loin des points noirs, aucun essai ne soutient la prévision."
    others = _setting_text(result, setting, skip=shown[0] if len(shown) == 1 else ())
    if others:
        place = "au réglage conseillé" if best else "au milieu de leur plage"
        hint += f" Les réglages absents d'un dessin sont tenus {place} : {others}."
    if len(pairs) > len(shown):
        hint += f" Paires moins influentes, non dessinées : {len(pairs) - len(shown)}."
    parts.append(write.say(hint, "hint"))
    if conclusion.simplified is not None:
        parts.append(
            write.say(
                "Un modèle limité aux effets démontrés prévoit mieux : préférez-le pour choisir un réglage."
            )
        )
    return parts


# --- Étapes 5 et 6 : toutes les réponses ensemble ----------------------------------------------


def _weak(models: dict[str, DOEModelResult]) -> list[str]:
    """Réponses dont le modèle prévoit moins bien que la simple moyenne des essais."""
    return [name for name, result in models.items() if result.fit_statistics["R2_predit"] < 0]


def _optimum_step(
    write: _Writer,
    models: dict[str, DOEModelResult],
    best: pd.Series | None,
    goals: dict[str, ResponseGoal],
    units: dict[str, str],
) -> list[Flowable]:
    if best is None:
        return [write.say("Aucun réglage optimal n'a encore été recherché.")]
    result = next(iter(models.values()))
    setting = {name: best[name] for name in result.factors}
    responses = [name for name in models if f"Prediction_{name}" in best]
    title = "Réglage calculé, à vérifier avant tout usage" if _weak(models) else "Réglage conseillé"
    parts: list[Flowable] = [write.say(f"{title} : {_setting_text(result, setting)}.", "answer")]
    # Les facteurs catégoriels prennent une colonne comme les autres ; au-delà de cinq, on passe à la suite.
    factors = varied_factors(result)
    chunks = [factors[start : start + 5] for start in range(0, len(factors), 5)]
    for chunk in chunks:
        for start in range(0, len(responses), 5):
            parts.append(
                optimum_chart(
                    models,
                    responses[start : start + 5],
                    chunk,
                    setting,
                    write.theme,
                    WIDTH,
                    goals=goals,
                    units=units,
                )
            )
    parts.append(
        write.say(
            "Le trait orange marque le réglage conseillé. Chaque courbe montre ce que devient la réponse si on "
            "s'en écarte : une courbe plate laisse de la liberté, une courbe raide demande un réglage précis.",
            "hint",
        )
    )
    if weak := _weak({name: models[name] for name in responses}):
        parts.append(
            write.say(
                f"Attention : le modèle de {_listed(weak)} ne sait pas prévoir un nouvel essai. Ce réglage "
                "reste une piste, à vérifier par des essais."
            )
        )
    edges = []
    for name in (name for name in factors if name in result.quantitative_factors):
        low, high = map(float, result.physical_domain(name))
        if min(abs(float(setting[name]) - low), abs(high - float(setting[name]))) <= 0.005 * (high - low):
            edges.append(name)
    if edges:
        parts.append(
            write.say(
                f"Au bord de la plage étudiée : {_listed(edges)}. Un réglage encore meilleur peut se trouver "
                "au-delà, mais seuls de nouveaux essais le diront."
            )
        )
    words = {
        "minimize": "Le plus bas possible",
        "maximize": "Le plus haut possible",
        "target": "Au plus près",
        "range": "Respecter la limite",
    }
    # Sans note de désirabilité, le tableau s'en tient aux prévisions.
    scored = all(f"Desirabilite_{name}" in best for name in responses)
    rows = [
        {
            "Réponse": with_unit(name, units.get(name, "")),
            "But": words[goals[name].goal] if name in goals else "–",
            "Valeur visée": goals[name].text(lambda value: french_number(value, 4)) if name in goals else "–",
            "Prévision": measure_text(
                float(best[f"Prediction_{name}"]), useful_digits(models[name].clean_original[name])
            ),
            "But atteint": _percent(float(best[f"Desirabilite_{name}"])) if scored else "",
        }
        for name in responses
    ]
    if rows:
        table = pd.DataFrame(rows)
        unused = [*([] if goals else ["But", "Valeur visée"]), *([] if scored else ["But atteint"])]
        parts += write.table(table.drop(columns=unused))
    if scored and len(responses) > 1:
        share = _percent(float(best["Desirabilite_globale"]))
        parts.append(write.say(f"Compromis entre toutes les réponses : {share} du but atteint."))
    return parts


def _prediction_step(
    write: _Writer,
    models: dict[str, DOEModelResult],
    best: pd.Series | None,
    goals: dict[str, ResponseGoal],
    confirmation: dict[str, ConfirmationAssessment],
    units: dict[str, str],
) -> list[Flowable]:
    parts: list[Flowable | list[Flowable]] = []
    for response, result in models.items():
        setting = middle_setting(result) if best is None else {name: best[name] for name in result.factors}
        checked = confirmation.get(response) if best is not None else None
        count = checked.n if checked else 1
        prediction = result.predict_physical(pd.DataFrame([setting])[result.factors], future_n=count).iloc[0]
        if result.config.deterministic:
            # Ni hasard ni intervalle : on montre où le vrai calcul devrait tomber.
            low, high = (float(bound[0]) for bound in result.likely_range([prediction["mean"]]))
            prediction = prediction.copy()
            prediction[["obs_ci_lower", "obs_ci_upper"]] = low, high
            prediction[["mean_ci_lower", "mean_ci_upper"]] = prediction["mean"]
        unit = units.get(response, "")
        mean, low, high = (float(prediction[name]) for name in ("mean", "obs_ci_lower", "obs_ci_upper"))
        digits = useful_digits(result.clean_original[response])
        # Une marge étroite demande des décimales de plus : « entre 23 et 23 » ne dit rien.
        while digits < 6 and low < high and measure_text(low, digits) == measure_text(high, digits):
            digits += 1
        text = f"{response} : {measure_text(mean, digits)} {unit}".strip() + " attendu"
        if result.config.deterministic and np.isfinite([low, high]).all():
            text += (
                f". Le vrai calcul devrait tomber entre {measure_text(low, digits)} et "
                f"{measure_text(high, digits)}, d'après l'erreur du modèle."
            )
        elif np.isfinite([low, high]).all():
            what = "un nouvel essai" if count == 1 else f"la moyenne de {count} essais"
            text += (
                f" ; {what} devrait tomber entre {measure_text(low, digits)} et {measure_text(high, digits)} (95 %)."
            )
        else:
            text += ". Sa marge d'erreur ne peut pas être calculée avec ces essais."
        block: list[Flowable] = [write.say(text, "answer")]
        predicted = result.fit_statistics["R2_predit"]
        if np.isfinite(predicted) and predicted < 0:
            block.append(
                write.say("Attention : ce modèle prévoit moins bien que la simple moyenne des essais.")
            )
        elif misses_an_effect(result) and checked is None:
            block.append(
                write.say(
                    "Attention : le modèle ne suit pas assez bien les mesures. L'écart réel peut être plus grand "
                    "que cette marge, seuls des essais de confirmation le diront."
                )
            )
        block.append(
            prediction_chart(
                result,
                prediction,
                write.theme,
                WIDTH,
                unit=unit,
                goal=goals.get(response),
                confirmation=checked,
            )
        )
        if checked is not None:
            block.append(write.say(f"{checked.status}. {checked.message}"))
        parts.append(block)
    hint = (
        "Prévision donnée au réglage conseillé. "
        if best is not None
        else "Faute de réglage optimal, la prévision est donnée au milieu des plages. "
    )
    simulated = all(result.config.deterministic for result in models.values())
    hint += (
        "Barre claire : où le vrai calcul devrait tomber."
        if simulated
        else "Barre foncée : marge sur la moyenne. Barre claire : marge sur de nouveaux essais."
    )
    parts.append(write.say(hint, "hint"))
    if best is not None and not confirmation:
        what = "lancer le calcul à ce réglage, pour le vérifier" if simulated else "trois essais de confirmation à ce réglage"
        parts.append(write.say(f"Reste à faire : {what}."))
    return parts


# --- Assemblage --------------------------------------------------------------------------------


def _run_numbers(result: DOEModelResult, lines: pd.Series) -> list[int]:
    """Numéro d'essai de chaque ligne analysée : il diffère de la ligne quand un essai manque."""
    data = result.clean_original
    if "RunOrder" not in data:
        return lines.astype(int).tolist()
    return data["RunOrder"].iloc[lines.astype(int) - 1].astype(int).tolist()


def _summary(
    write: _Writer,
    models: dict[str, DOEModelResult],
    conclusions: dict[str, Conclusion],
    best: pd.Series | None,
) -> list[Flowable]:
    sentences = []
    for response in models:
        conclusion = conclusions.get(response)
        if conclusion is None:
            continue
        small = {size.factor for size in conclusion.sizes if size.verdict in {TOO_SMALL, LIKELY_SMALL}}
        counting = [name for name in conclusion.ranking if name not in small]
        if counting:
            verb = "compte" if len(counting) == 1 else "comptent"
            text = f"{response} : {_listed(counting)} {verb}"
            text += ", du plus fort au plus faible" if len(counting) > 1 else ""
        elif small:
            text = f"{response} : aucun effet démontré n'atteint l'écart qui compte"
        elif conclusion.useful and conclusion.confidence != UNUSABLE:
            text = f"{response} : aucun réglage n'a d'effet utile"
        else:
            text = f"{response} : aucun effet démontré"
        sentences.append(f"{text} (confiance : {conclusion.confidence.lower()}).")
    if best is not None:
        title = "Réglage calculé, à vérifier avant tout usage" if _weak(models) else "Réglage conseillé"
        sentences.append(f"{title} : {_setting_text(next(iter(models.values())), dict(best))}.")
    if not sentences:
        return []
    box = Table([[[write.say(text) for text in sentences]]], colWidths=[WIDTH])
    box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(write.theme.panel)),
                ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(write.theme.accent)),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return [box, Spacer(1, 8)]


def _plan_text(design: pd.DataFrame, metadata: dict, models: dict[str, DOEModelResult]) -> str:
    name = metadata.get("name", metadata.get("plan_type", "non renseigné"))
    text = f"Plan : {name}, {len(design)} essais"
    text += ", dans un ordre tiré au sort." if metadata.get("randomized") else "."
    if (blocks := metadata.get("blocks", 1)) and isinstance(blocks, int) and blocks > 1:
        text += f" {blocks} blocs."
    if models:
        result = next(iter(models.values()))
        ranges = []
        for factor in result.factors:
            if factor in result.categorical_factors:
                levels = sorted(result.clean_original[factor].unique().tolist(), key=str)
                ranges.append(f"{factor} ({', '.join(map(str, levels))})")
            else:
                low, high = (show_level(float(value)) for value in result.physical_domain(factor))
                ranges.append(f"{factor} ({low} à {high} {factor_unit(result, factor)}".rstrip() + ")")
        text += f" Réglages étudiés : {', '.join(ranges)}."
    return text


def _decorate(theme: ReportTheme, project_name: str, date: str):
    band = 2.5 * cm
    name = " ".join(printable(project_name).split())

    def footer(canvas, document) -> None:
        canvas.setFont(theme.font, 7.5)
        canvas.setFillColor(colors.HexColor(theme.ink_soft))
        canvas.drawString(MARGIN, 0.8 * cm, name[:90])
        canvas.drawRightString(A4[0] - MARGIN, 0.8 * cm, f"Page {document.page}")

    def first(canvas, document) -> None:
        canvas.saveState()
        canvas.setFillColor(colors.HexColor(theme.brand))
        canvas.rect(0, A4[1] - band, A4[0], band, stroke=0, fill=1)
        x = MARGIN
        if theme.logo is not None and Path(theme.logo).exists():
            side = 1.6 * cm
            canvas.drawImage(
                str(theme.logo),
                x,
                A4[1] - band / 2 - side / 2,
                side,
                side,
                mask="auto",
                preserveAspectRatio=True,
                anchor="w",
            )
            x += side + 0.4 * cm
        canvas.setFillColor(colors.white)
        room = A4[0] - MARGIN - x
        size = 17.0
        while size > 9 and stringWidth(name, theme.bold, size) > room:
            size -= 0.5
        canvas.setFont(theme.bold, size)
        canvas.drawString(x, A4[1] - band / 2 + 2, name)
        canvas.setFont(theme.font, 9)
        canvas.drawString(x, A4[1] - band / 2 - 13, f"Rapport de plan d'expérience, {date}")
        footer(canvas, document)
        canvas.restoreState()

    def later(canvas, document) -> None:
        canvas.saveState()
        footer(canvas, document)
        canvas.restoreState()

    return first, later


def build_pdf_report(
    *,
    project_name: str,
    design: pd.DataFrame,
    models: dict[str, DOEModelResult],
    diagnostics: dict[str, DiagnosticResult],
    design_metadata: dict,
    recommendations: Iterable[str] = (),
    optimization: pd.DataFrame | None = None,
    confirmation: dict[str, ConfirmationAssessment] | None = None,
    conclusions: dict[str, Conclusion] | None = None,
    goals: Iterable[ResponseGoal] = (),
    units: dict[str, str] | None = None,
    theme: ReportTheme | None = None,
    summary: Chapter | None = None,
    opening: Sequence[Chapter] = (),
    closing: Sequence[Chapter] = (),
) -> bytes:
    """Rapport PDF illustré, dans l'ordre de l'analyse : de l'ANOVA à la prédiction.

    ``conclusions`` évite de refaire celles déjà affichées ; les manquantes sont calculées.
    ``goals`` et ``units`` (unité de chaque réponse) complètent les graphiques.
    ``theme`` remplace les couleurs, les polices ou le logo.
    ``summary``, ``opening`` et ``closing`` racontent l'étude avant et après l'analyse ; les étapes
    de l'analyse prennent alors la suite de leur numérotation.
    """
    theme = theme or ReportTheme()
    write = _Writer(theme)
    units = units or {}
    wanted = {goal.response: goal for goal in goals}
    best = optimization.iloc[0] if models and optimization is not None and not optimization.empty else None

    known = dict(conclusions or {})
    pairs: dict[str, list[InteractionPair]] = {}
    for response, result in models.items():
        if result.config.mixture_factors:
            continue
        pairs[response] = analyze_interactions(result) if len(result.factors) > 1 else []
        if response not in known:
            known[response] = conclude(
                result, diagnostics[response], unit=units.get(response, ""), interactions=pairs[response]
            )

    runs = runs_chart(models, wanted, theme, WIDTH, units) if models else None
    story: list[Flowable] = [Spacer(1, 1.6 * cm)]
    if summary is not None:
        story += _chapter_parts(write, summary, runs)
    story += _summary(write, models, known, best)
    for number, chapter in enumerate(opening, start=1):
        story += write.step(number, chapter.title, _chapter_parts(write, chapter, runs), 2)
    done = len(opening)
    if opening:
        story.append(PageBreak())
    else:
        story.append(write.say(_plan_text(design, design_metadata, models)))
    write.simulated = any(result.config.deterministic for result in models.values())
    for index, (response, result) in enumerate(models.items()):
        conclusion, unit = known.get(response), units.get(response, "")
        setting = None if best is None else {name: best[name] for name in result.factors}
        if index:
            story.append(PageBreak())
        if len(models) > 1:
            story.append(write.say(f"Réponse étudiée : {with_unit(response, unit)}", "response"))
        story += write.step(done + 1, "Analyse de variance (ANOVA)", _anova_step(write, result))
        story += write.step(
            done + 2, "Qualité du modèle", _quality_step(write, result, diagnostics[response], conclusion, unit)
        )
        story += write.step(
            done + 3,
            "Effets et interactions",
            _effects_step(write, result, conclusion, pairs.get(response, []), unit),
        )
        story += write.step(
            done + 4, "Surfaces de réponse", _surface_step(write, result, conclusion, setting, unit)
        )
    if models:
        several = len(models) > 1
        if several:
            story.append(PageBreak())
        story += write.step(
            done + 5,
            "Réglage optimal",
            _optimum_step(write, models, best, wanted, units),
            above="Toutes les réponses ensemble" if several else "",
        )
        story += write.step(
            done + 6, "Prédiction", _prediction_step(write, models, best, wanted, confirmation or {}, units), 1
        )
    else:
        story.append(write.say("Aucune analyse n'a encore été calculée."))

    write.simulated = False
    for number, chapter in enumerate(closing, start=done + 7):
        story += write.step(number, chapter.title, _chapter_parts(write, chapter, runs), 2)

    advice = list(recommendations)
    # Un récit complet dit lui-même la suite à donner.
    if known and not closing:
        advice = [
            *(
                f"{name} : {item.next_step}" if len(known) > 1 else item.next_step
                for name, item in known.items()
            ),
            *advice,
        ]
    if advice:
        story += [
            CondPageBreak(3 * cm),
            write.say("Et maintenant", "step"),
            *write.bullets(dict.fromkeys(advice)),
        ]

    story += [CondPageBreak(9 * cm), write.say("Annexe", "response")]
    for response, result in models.items():
        story.append(write.say(f"Coefficients du modèle : {response}", "detail"))
        story += write.table(_coefficient_table(result))
        if result.model_units == "coded":
            story.append(
                write.say("Réglages codés : −1 en bas de la plage, 0 au milieu, +1 en haut.", "hint")
            )
        if result.transform == "log":
            story.append(
                write.say("Coefficients calculés sur le logarithme népérien de la réponse.", "hint")
            )
        elif result.transform not in (None, 1):
            story.append(write.say(f"Réponse transformée avant le calcul : {result.transform}.", "hint"))
    story.append(write.say("Essais réalisés", "detail"))
    story += write.table(design)
    if isinstance(story[-1], Spacer):
        # Un blanc final déborderait parfois sur une page vide.
        story.pop()

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=MARGIN - 6,
        rightMargin=MARGIN - 6,
        topMargin=1.3 * cm,
        bottomMargin=1.5 * cm,
        title=f"Rapport de plan d'expérience : {project_name}",
        lang="fr-FR",
    )
    first, later = _decorate(theme, project_name, datetime.now().strftime("%d/%m/%Y"))
    document.build(story, onFirstPage=first, onLaterPages=later)
    return buffer.getvalue()


def _coefficient_table(result: DOEModelResult) -> pd.DataFrame:
    source = result.coefficients
    table = pd.DataFrame(
        {
            "Terme": source["Terme"]
            .astype(str)
            .replace("Intercept", "Constante")
            .str.replace(":", " × ", regex=False),
            "Coefficient": source["Coefficient"],
        }
    )
    if source["p"].notna().any():
        low, high = (name for name in source if name.startswith("IC_"))
        level = low.split("_")[1]
        table[f"Au moins ({level}\u00a0%)"] = source[low]
        table[f"Au plus ({level}\u00a0%)"] = source[high]
        table["p"] = source["p"].map(_p_text)
    return table
