"""Graphiques du rapport PDF, dessinés en vectoriel avec ReportLab, sans navigateur ni Streamlit."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image as Picture
from reportlab.graphics.shapes import (
    Circle,
    Drawing,
    Image,
    Line,
    Polygon,
    PolyLine,
    Rect,
    String,
)
from reportlab.lib import colors
from reportlab.pdfbase.pdfmetrics import stringWidth
from scipy import stats

from .conclusions import french_number
from .confirmation import ConfirmationAssessment
from .diagnostics import DiagnosticResult
from .formatting import measure_text, useful_digits
from .interactions import CLEAR, InteractionPair
from .modeling import DOEModelResult
from .optimization import ResponseGoal
from .report_theme import ReportTheme, printable

SMALL = 7.0
NORMAL = 8.0


def ticks(low: float, high: float, count: int = 5) -> tuple[list[float], int]:
    """Graduations rondes entre deux bornes, avec le nombre de décimales à afficher."""
    span = high - low
    if not np.isfinite(span) or span <= 0:
        return [low], 2
    raw = span / max(count, 1)
    power = 10.0 ** np.floor(np.log10(raw))
    step = next(factor * power for factor in (1, 2, 5, 10) if factor * power >= raw * 0.999)
    first = np.ceil(low / step - 1e-9)
    last = np.floor(high / step + 1e-9)
    decimals = int(max(0, -np.floor(np.log10(step) + 1e-9)))
    return [float(index * step) for index in np.arange(first, last + 1)], decimals


def _tick_text(value: float, decimals: int) -> str:
    if abs(value) >= 1e6 or decimals > 5:
        return french_number(value)
    # Ajouter zéro évite d'écrire « −0 ».
    return f"{round(value, decimals) + 0.0:.{decimals}f}".replace(".", ",").replace("-", "−")


def shorten(text: str, font: str, size: float, width: float) -> str:
    """Coupe un texte trop long pour la place disponible."""
    if stringWidth(text, font, size) <= width:
        return text
    while text and stringWidth(text + "…", font, size) > width:
        text = text[:-1]
    return text.rstrip() + "…"


def shorten_term(text: str, font: str, size: float, width: float) -> str:
    """Comme ``shorten``, mais chaque facteur d'une interaction garde le début de son nom."""
    names = text.split(" × ")
    if len(names) == 1 or stringWidth(text, font, size) <= width:
        return shorten(text, font, size, width)
    room = width - (len(names) - 1) * stringWidth(" × ", font, size)
    short: dict[str, str] = {}
    # Les noms courts sont servis d'abord ; la place qu'ils laissent revient aux longs.
    waiting = sorted(dict.fromkeys(names), key=lambda name: stringWidth(name, font, size))
    for index, name in enumerate(waiting):
        short[name] = shorten(name, font, size, room / (len(waiting) - index))
        room -= stringWidth(short[name], font, size)
    return " × ".join(short[name] for name in names)


def with_unit(name: str, unit: str) -> str:
    return f"{name} ({unit})" if unit else name


def factor_unit(result: DOEModelResult, factor: str) -> str:
    return str(result.factor_metadata.get(factor, {}).get("unit") or "")


def show_level(value: Any) -> str:
    if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
        return french_number(float(value), 4)
    return str(value)


class _Pen:
    """Écrit et trace sur un dessin avec les couleurs et polices du thème."""

    def __init__(self, width: float, height: float, theme: ReportTheme) -> None:
        self.drawing = Drawing(width, height)
        self.theme = theme

    def text(
        self,
        x: float,
        y: float,
        text: str,
        *,
        size: float = SMALL,
        bold: bool = False,
        color: str | None = None,
        anchor: str = "start",
        width: float | None = None,
    ) -> None:
        font = self.theme.bold if bold else self.theme.font
        text = printable(text)
        if width is not None:
            text = shorten(text, font, size, width)
        self.drawing.add(
            String(
                x,
                y,
                text,
                fontName=font,
                fontSize=size,
                fillColor=colors.toColor(color or self.theme.ink),
                textAnchor=anchor,
            )
        )

    def line(
        self,
        points: Sequence[tuple[float, float]],
        color: str,
        width: float = 0.5,
        dash: list[float] | None = None,
    ) -> None:
        style = {"strokeColor": colors.toColor(color), "strokeWidth": width, "strokeDashArray": dash}
        if len(points) == 2:
            self.drawing.add(Line(*points[0], *points[1], **style))
        else:
            flat = [value for point in points for value in point]
            self.drawing.add(PolyLine(flat, strokeLineJoin=1, strokeLineCap=1, **style))

    def rect(self, x: float, y: float, width: float, height: float, color: str, opacity: float = 1.0) -> None:
        self.drawing.add(
            Rect(
                x,
                y,
                width,
                height,
                fillColor=colors.toColor(color),
                fillOpacity=opacity,
                strokeColor=None,
                strokeWidth=0,
            )
        )

    def area(self, points: Sequence[tuple[float, float]], color: str, opacity: float) -> None:
        flat = [value for point in points for value in point]
        self.drawing.add(
            Polygon(
                flat,
                fillColor=colors.toColor(color),
                fillOpacity=opacity,
                strokeColor=None,
                strokeWidth=0,
            )
        )

    def dot(self, x: float, y: float, color: str, radius: float = 2.6, ring: float = 0.8) -> None:
        self.drawing.add(
            Circle(
                x,
                y,
                radius,
                fillColor=colors.toColor(color),
                strokeColor=colors.white,
                strokeWidth=ring,
            )
        )


class _Panel:
    """Zone de tracé avec ses axes. Le nom de l'axe vertical se lit à plat, au-dessus."""

    def __init__(
        self,
        pen: _Pen,
        box: tuple[float, float, float, float],
        x_range: tuple[float, float],
        y_range: tuple[float, float],
    ) -> None:
        self.pen = pen
        self.x, self.y, self.width, self.height = box
        # Un facteur resté sur un seul réglage n'a pas de plage : on lui en donne une pour le tracé.
        self.x_range = x_range if x_range[1] > x_range[0] else (x_range[0] - 0.5, x_range[0] + 0.5)
        self.y_range = y_range

    def at(self, x: float, y: float) -> tuple[float, float]:
        left, right = self.x_range
        low, high = self.y_range
        return (
            self.x + (x - left) / (right - left) * self.width,
            self.y + (y - low) / (high - low) * self.height,
        )

    def frame(
        self,
        *,
        title: str = "",
        x_name: str = "",
        y_name: str = "",
        x_ticks: list[tuple[float, str]] | None = None,
        show_y: bool = True,
        grid: bool = True,
        y_count: int = 5,
    ) -> None:
        pen, theme = self.pen, self.pen.theme
        values, decimals = ticks(*self.y_range, y_count)
        for value in values:
            _, y = self.at(self.x_range[0], value)
            if grid:
                pen.line([(self.x, y), (self.x + self.width, y)], theme.grid)
            if show_y:
                pen.text(self.x - 4, y - 2.4, _tick_text(value, decimals), color=theme.ink_soft, anchor="end")
        if x_ticks is None:
            positions, places = ticks(*self.x_range, max(2, int(self.width / 38)))
            x_ticks = [(value, _tick_text(value, places)) for value in positions]
        for value, label in x_ticks:
            x, _ = self.at(value, self.y_range[0])
            pen.line([(x, self.y), (x, self.y - 2.5)], theme.muted)
            pen.text(x, self.y - 10.5, label, color=theme.ink_soft, anchor="middle")
        pen.line([(self.x, self.y), (self.x + self.width, self.y)], theme.muted, 0.7)
        middle = self.x + self.width / 2
        if x_name:
            pen.text(
                middle, self.y - 20.5, x_name, color=theme.ink_soft, anchor="middle", width=self.width + 20
            )
        top = self.y + self.height + 8
        if y_name:
            pen.text(self.x - 24, top, y_name, color=theme.ink_soft, width=self.width + 24)
            top += 11
        if title:
            pen.text(self.x - 24, top, title, size=NORMAL + 0.5, bold=True, width=self.width + 30)

    def curve(
        self, x: np.ndarray, y: np.ndarray, color: str, width: float = 1.5, dash: list[float] | None = None
    ) -> None:
        """Trace une courbe, limitée à la zone et interrompue là où elle n'existe pas."""
        low, high = self.y_range
        piece: list[tuple[float, float]] = []
        for first, second in zip(x, y):
            if np.isfinite(second) and low - 1e-9 <= second <= high + 1e-9:
                piece.append(self.at(first, second))
                continue
            if len(piece) > 1:
                self.pen.line(piece, color, width, dash)
            piece = []
        if len(piece) > 1:
            self.pen.line(piece, color, width, dash)


def _padded(values: np.ndarray, share: float = 0.07) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return 0.0, 1.0
    low, high = float(values.min()), float(values.max())
    margin = share * (high - low) or 0.05 * abs(high) or 1.0
    return low - margin, high + margin


def _legend(pen: _Pen, x: float, y: float, entries: list[tuple[str, str, str]]) -> None:
    """Légende sur une ligne : (forme, couleur, texte)."""
    for shape, color, label in entries:
        if shape == "bar":
            pen.rect(x, y - 0.5, 8, 6, color)
        elif shape == "dot":
            pen.dot(x + 4, y + 2.5, color, 3)
        elif shape == "band":
            pen.rect(x, y - 0.5, 8, 6, color, 0.16)
        else:
            pen.line([(x - 1, y + 2.5), (x + 9, y + 2.5)], color, 1.2, [3, 2] if shape == "dash" else None)
        pen.text(x + 13, y, label, color=pen.theme.ink_soft)
        x += 13 + stringWidth(label, pen.theme.font, SMALL) + 16


def varied_factors(result: DOEModelResult) -> list[str]:
    """Facteurs ayant pris au moins deux réglages dans les essais analysés."""
    return [name for name in result.factors if result.clean_original[name].nunique() > 1]


def middle_setting(result: DOEModelResult) -> dict[str, Any]:
    """Réglage au milieu de chaque plage ; pour une catégorie, le niveau le plus essayé."""
    setting: dict[str, Any] = {}
    for factor in result.factors:
        if factor in result.categorical_factors:
            setting[factor] = result.clean_original[factor].mode().iloc[0]
        else:
            low, high = result.physical_domain(factor)
            setting[factor] = (float(low) + float(high)) / 2
    return setting


def _levels(result: DOEModelResult, factor: str) -> list[Any]:
    known = list(result.factor_metadata.get(factor, {}).get("levels") or [])
    tried = result.clean_original[factor].unique().tolist()
    return [level for level in known if level in tried] or sorted(tried, key=str)


def _along(result: DOEModelResult, factor: str, setting: dict[str, Any]) -> pd.DataFrame:
    """Prévision quand un seul facteur parcourt sa plage."""
    if factor in result.categorical_factors:
        values = _levels(result, factor)
    else:
        low, high = result.physical_domain(factor)
        values = np.linspace(float(low), float(high), 41).tolist()
    frame = pd.DataFrame([{**setting, factor: value} for value in values])
    return result.predict_physical(frame[result.factors], alpha=result.config.alpha)


def runs_chart(
    models: dict[str, DOEModelResult],
    goals: dict[str, ResponseGoal],
    theme: ReportTheme,
    width: float,
    units: dict[str, str] | None = None,
) -> Drawing:
    """Les mesures dans l'ordre de réalisation, avec la limite demandée s'il y en a une."""
    units = units or {}
    left, high = 34.0, 62.0
    row_height = high + 38
    pen = _Pen(width, row_height * len(models) + 12, theme)
    for row, (response, result) in enumerate(models.items()):
        values = result.clean_original[response].to_numpy(dtype=float)
        goal = goals.get(response)
        limits = sorted({goal.lower, goal.upper} if goal.goal == "target" else set(goal.marks)) if goal else []
        order = np.arange(1, len(values) + 1)
        box = (left, pen.drawing.height - (row + 1) * row_height + 12, width - left - 6, high)
        panel = _Panel(pen, box, (0.4, len(values) + 0.6), _padded(np.append(values, limits), 0.1))
        step = max(1, -(-len(values) // 25))
        panel.frame(
            y_name=with_unit(response, units.get(response, "")),
            x_ticks=[(number, str(number)) for number in order[::step]],
            y_count=4,
        )
        for limit in limits:
            pen.line([panel.at(place, limit) for place in panel.x_range], theme.limit, 1.1, [4, 3])
        if limits:
            name = "pointillés : limites demandées" if len(limits) > 1 else "pointillé : limite demandée"
            pen.text(width - 6, panel.y + high + 8, name, color=theme.ink_soft, anchor="end")
        for number, value in zip(order, values):
            pen.dot(*panel.at(number, value), theme.primary)
    return pen.drawing


# --- Étape 1 : analyse de variance -------------------------------------------------------------


def effect_sizes(result: DOEModelResult) -> tuple[pd.DataFrame, float, str]:
    """Taille de chaque effet, seuil éventuel et nom de l'axe.

    Une barre par ligne d'ANOVA, pour qu'un facteur à plusieurs niveaux garde un seul verdict.
    """
    alpha = result.config.alpha
    if result.lenth is not None:
        table = result.lenth.effects
        sizes = pd.DataFrame(
            {"Terme": table["Terme"], "Taille": table["Effet"].abs(), "Net": table["Important"]}
        )
        threshold, axis = result.lenth.margin, "Taille de l'effet, dans l'unité de la réponse"
    elif result.config.deterministic or not result.fit_statistics["Tests_valides"]:
        table = result.coefficients.dropna(subset=["Effet_2xCoef"])
        sizes = pd.DataFrame({"Terme": table["Terme"], "Taille": table["Effet_2xCoef"].abs(), "Net": True})
        threshold, axis = np.nan, "Taille de l'effet, dans l'unité de la réponse"
    else:
        table = result.anova.dropna(subset=["p"])
        freedom = float(result.model.df_resid)
        # Ramené à l'échelle du t, chaque test se compare au même seuil, quel que soit son DDL.
        equivalent = stats.t.isf(np.clip(table["p"] / 2, 1e-300, 0.5), freedom)
        direct = (table["DDL"] == 1) & np.isfinite(table["F"]) & (result.split_plot is None)
        size = np.where(direct, np.sqrt(table["F"].where(direct, 0.0)), equivalent)
        sizes = pd.DataFrame({"Terme": table["Source"], "Taille": size, "Net": table["p"] <= alpha})
        threshold, axis = float(stats.t.ppf(1 - alpha / 2, freedom)), "Effet standardisé |t|"
    sizes["Terme"] = sizes["Terme"].astype(str).str.replace(":", " × ", regex=False)
    return sizes.sort_values("Taille", ascending=False, ignore_index=True), threshold, axis


def pareto_chart(result: DOEModelResult, theme: ReportTheme, width: float, *, most: int = 18) -> Drawing:
    """Effets classés du plus fort au plus faible, comparés au seuil du hasard."""
    sizes, threshold, axis = effect_sizes(result)
    hidden = max(0, len(sizes) - most)
    sizes = sizes.head(most)
    row = 15.0
    bottom, top = 30.0, 34.0 if np.isfinite(threshold) else 6.0
    height = bottom + top + row * len(sizes)
    pen = _Pen(width, height, theme)
    names = [stringWidth(name, theme.font, NORMAL) for name in sizes["Terme"]]
    left = min(max(names, default=0.0) + 10, width * 0.4)
    largest = float(np.nanmax([sizes["Taille"].max(), threshold if np.isfinite(threshold) else 0.0, 1e-12]))
    panel = _Panel(pen, (left, bottom, width - left - 34, row * len(sizes)), (0, largest * 1.02), (0, 1))
    positions, places = ticks(0, largest, 6)
    for value in positions:
        x, _ = panel.at(value, 0)
        pen.line([(x, bottom), (x, bottom + panel.height)], theme.grid)
        pen.text(x, bottom - 10, _tick_text(value, places), color=theme.ink_soft, anchor="middle")
    title = axis + (f" ({hidden} effets plus faibles non montrés)" if hidden else "")
    pen.text(left + panel.width / 2, bottom - 21, title, color=theme.ink_soft, anchor="middle")
    for index, line in enumerate(sizes.itertuples()):
        y = bottom + panel.height - row * (index + 1)
        x, _ = panel.at(line.Taille, 0)
        pen.rect(left, y + 2.5, x - left, row - 5, theme.primary if line.Net else theme.muted)
        name = shorten_term(line.Terme, theme.font, NORMAL, left - 7)
        pen.text(left - 5, y + 4.8, name, size=NORMAL, anchor="end")
    pen.line([(left, bottom), (left, bottom + panel.height)], theme.muted, 0.7)
    if np.isfinite(threshold):
        x, _ = panel.at(threshold, 0)
        pen.line([(x, bottom), (x, bottom + panel.height + 3)], theme.limit, 1.1, [4, 3])
        pen.text(
            min(max(x, left + 45), width - 60),
            bottom + panel.height + 6,
            f"Seuil : {french_number(threshold)}",
            anchor="middle",
        )
        _legend(
            pen,
            left,
            height - 9,
            [("bar", theme.primary, "au-delà du seuil"), ("bar", theme.muted, "dans la zone du hasard")],
        )
    for index, size in enumerate(sizes["Taille"]):
        # Les valeurs passent devant le trait du seuil, sur un fond blanc qui les garde lisibles.
        label = french_number(size) if size > 1e-9 * largest else "0"
        x, y = panel.at(size, 0)[0] + 2, bottom + panel.height - row * (index + 1)
        pen.rect(x, y + 3, stringWidth(label, theme.font, SMALL) + 2, row - 6, "#ffffff")
        pen.text(x + 1, y + 4.8, label, color=theme.ink_soft)
    return pen.drawing


# --- Étape 2 : qualité du modèle ---------------------------------------------------------------


def quality_charts(
    result: DOEModelResult, diagnostic: DiagnosticResult, theme: ReportTheme, width: float, unit: str = ""
) -> Drawing:
    """Mesuré contre calculé, droite de Henry, puis les deux contrôles des écarts."""
    gap, left = 26.0, 34.0
    size = (width - 2 * left - gap) / 2
    high = 128.0
    run = "calcul" if result.config.deterministic else "essai"
    fitted = np.asarray(result.model.fittedvalues, dtype=float)
    observed = np.asarray(result.model.model.endog, dtype=float)
    transformed = result.transform not in (None, 1)
    scale = "réponse transformée" if transformed else with_unit(result.response, unit)
    rows = 2
    row_height = high + 62
    pen = _Pen(width, rows * row_height, theme)

    def box(row: int, column: int) -> tuple[float, float, float, float]:
        return left + column * (size + gap + left), (rows - 1 - row) * row_height + 28, size, high

    both = _padded(np.concatenate([observed, fitted]))
    panel = _Panel(pen, box(0, 0), both, both)
    panel.frame(
        title="Mesuré ou calculé : les points suivent-ils la ligne ?",
        x_name=f"Calculé par le modèle, {scale}",
        y_name="Mesuré",
    )
    pen.line([panel.at(both[0], both[0]), panel.at(both[1], both[1])], theme.limit, 1.1, [4, 3])
    for x, y in zip(fitted, observed):
        pen.dot(*panel.at(x, y), theme.primary)
    residuals = diagnostic.influence["Residu_standardise"].to_numpy(dtype=float)
    numbers = diagnostic.influence["Observation"].to_numpy()
    known = np.isfinite(residuals)
    count = int(known.sum())
    order = np.argsort(residuals[known])
    ranked = residuals[known][order]
    expected = stats.norm.ppf((np.arange(1, count + 1) - 0.5) / max(count, 1))
    vertical = _padded(np.append(residuals[known], [-2.3, 2.3]))
    if count > 1:
        # La droite passe par les quartiles : un point aberrant ne peut pas la tirer vers lui.
        quarter = stats.norm.ppf(0.75)
        first, third = np.percentile(ranked, [25, 75])
        slope, center = (third - first) / (2 * quarter), (first + third) / 2
        panel = _Panel(pen, box(0, 1), _padded(expected), vertical)
        panel.frame(
            title="Droite de Henry : les écarts ressemblent-ils au hasard ?",
            x_name="Écart attendu si seul le hasard joue",
            y_name="Écart observé (standardisé)",
        )
        ends = np.linspace(*panel.x_range, 200)
        panel.curve(ends, center + slope * ends, theme.limit, 1.1, [4, 3])
        for x, y in zip(expected, ranked):
            pen.dot(*panel.at(x, y), theme.primary)

    for column, (values, title, name) in enumerate(
        [
            (fitted, "Écarts selon la valeur calculée", f"Calculé par le modèle, {scale}"),
            (numbers.astype(float), f"Écarts dans l'ordre des {run}s", f"Numéro du {run}" if run == "calcul" else "Numéro de ligne de l'essai"),
        ]
    ):
        panel = _Panel(pen, box(1, column), _padded(values), vertical)
        panel.frame(title=title, x_name=name, y_name="Écart standardisé")
        for level, dash in ((-2.0, [4, 3]), (0.0, None), (2.0, [4, 3])):
            start, end = panel.at(panel.x_range[0], level), panel.at(panel.x_range[1], level)
            pen.line([start, end], theme.ink_soft, 0.8, dash)
        for x, y, number in zip(values[known], residuals[known], numbers[known]):
            far = abs(y) > 2
            pen.dot(*panel.at(x, y), theme.accent if far else theme.primary)
            if far:
                px, py = panel.at(x, y)
                near_edge = px > panel.x + panel.width - 40
                pen.text(
                    px - 5 if near_edge else px + 5,
                    py - 2.5,
                    f"{run} {number}",
                    anchor="end" if near_edge else "start",
                )
    return pen.drawing


# --- Étape 3 : effets et interactions ----------------------------------------------------------


def main_effects_chart(
    result: DOEModelResult,
    active: Sequence[str],
    theme: ReportTheme,
    width: float,
    unit: str = "",
) -> Drawing:
    """Réponse prévue quand chaque facteur parcourt sa plage, les autres restant au milieu."""
    factors = varied_factors(result)
    columns = min(4 if len(factors) == 4 else 3, len(factors))
    rows = -(-len(factors) // columns)
    left, gap, high = 32.0, 22.0, 100.0
    size = min((width - left - gap * (columns - 1)) / columns, 220.0)
    row_height = high + 38
    pen = _Pen(width, rows * row_height + 14, theme)
    setting = middle_setting(result)
    tables = {factor: _along(result, factor, setting) for factor in factors}
    means = np.concatenate([table["mean"].to_numpy(dtype=float) for table in tables.values()])
    margins = np.concatenate(
        [table[["mean_ci_lower", "mean_ci_upper"]].to_numpy(dtype=float).ravel() for table in tables.values()]
    )
    low, high_value = _padded(means)
    span = high_value - low
    # Un intervalle très large ne doit pas écraser les courbes.
    finite = margins[np.isfinite(margins)]
    if len(finite):
        low = max(min(low, float(finite.min())), low - span)
        high_value = min(max(high_value, float(finite.max())), high_value + span)
    limits = (low, high_value)
    for index, factor in enumerate(factors):
        row, column = divmod(index, columns)
        table = tables[factor]
        categorical = factor in result.categorical_factors
        x = np.arange(len(table), dtype=float) if categorical else table[factor].to_numpy(dtype=float)
        x_range = (-0.5, len(table) - 0.5) if categorical else (float(x[0]), float(x[-1]))
        labels = None
        if categorical:
            room = size / len(table)
            labels = [
                (place, shorten(str(level), theme.font, SMALL, room - 2))
                for place, level in enumerate(table[factor])
            ]
        color = theme.primary if factor in active else theme.muted
        box = (left + column * (size + gap), (rows - 1 - row) * row_height + 26, size, high)
        panel = _Panel(pen, box, x_range, limits)
        panel.frame(x_name=with_unit(factor, factor_unit(result, factor)), x_ticks=labels, show_y=column == 0)
        bottom = np.clip(table["mean_ci_lower"].to_numpy(dtype=float), *limits)
        top = np.clip(table["mean_ci_upper"].to_numpy(dtype=float), *limits)
        mean = table["mean"].to_numpy(dtype=float)
        if categorical:
            for place, value in enumerate(mean):
                if np.isfinite(bottom[place]):
                    pen.line([panel.at(place, bottom[place]), panel.at(place, top[place])], color, 1.0)
                pen.dot(*panel.at(place, value), color, 3.4)
            continue
        if np.isfinite(bottom).all() and np.isfinite(top).all():
            outline = [panel.at(a, b) for a, b in zip(x, top)]
            outline += [panel.at(a, b) for a, b in zip(x[::-1], bottom[::-1])]
            pen.area(outline, color, 0.16)
        panel.curve(x, mean, color, 1.8)
    entries = [("line", theme.primary, "effet visible"), ("line", theme.muted, "aucun effet visible")]
    if len(finite):
        entries.append(("band", theme.primary, f"marge d'erreur à {_percent(result.config.alpha)}"))
    title = f"{with_unit(result.response, unit)}, prévision"
    pen.text(0, pen.drawing.height - 8, title, color=theme.ink_soft, width=width * 0.4)
    _legend(pen, width * 0.42, pen.drawing.height - 8, entries)
    return pen.drawing


def _percent(alpha: float) -> str:
    return f"{french_number(100 * (1 - alpha))} %"


def interaction_chart(
    answers: Sequence[InteractionPair],
    result: DOEModelResult,
    theme: ReportTheme,
    width: float,
    unit: str = "",
) -> Drawing:
    """Une case par paire : droites parallèles sans interaction, écartées ou croisées sinon."""
    shown = [answer for answer in answers if answer.lines is not None]
    columns = min(3, len(shown))
    rows = -(-len(shown) // columns)
    left, gap, high = 32.0, 24.0, 88.0
    size = min((width - left - gap * (columns - 1)) / columns, 220.0)
    row_height = high + 58
    pen = _Pen(width, rows * row_height + 12, theme)
    pen.text(
        0, pen.drawing.height - 8, f"{with_unit(result.response, unit)}, prévision", color=theme.ink_soft
    )
    limits = _padded(np.concatenate([answer.lines["Prevision"].to_numpy(dtype=float) for answer in shown]))
    for index, answer in enumerate(shown):
        row, column = divmod(index, columns)
        clear = answer.status == CLEAR
        palette = (
            [theme.primary, theme.accent, theme.third]
            if clear
            else [theme.ink_soft, theme.muted, theme.muted]
        )
        dashes = [None, None, None, [4, 2], [4, 2], [4, 2]]
        lines = answer.lines
        positions = lines[answer.first]
        categorical = answer.first in result.categorical_factors
        levels = list(dict.fromkeys(positions))
        x_range = (
            (-0.3, len(levels) - 0.7) if categorical else (float(positions.min()), float(positions.max()))
        )
        labels = None
        if categorical:
            labels = [
                (place, shorten(str(level), theme.font, SMALL, size / len(levels) - 2))
                for place, level in enumerate(levels)
            ]
        x0 = left + column * (size + gap)
        y0 = (rows - 1 - row) * row_height + 26
        if not clear:
            pen.rect(x0, y0, size, high, theme.panel)
        panel = _Panel(pen, (x0, y0, size, high), x_range, limits)
        panel.frame(
            x_name=with_unit(answer.first, factor_unit(result, answer.first)),
            x_ticks=labels,
            show_y=column == 0,
            y_count=4,
        )
        title = shorten_term(f"{answer.first} × {answer.second}", theme.bold, NORMAL, size)
        pen.text(x0, y0 + high + 16, title, size=NORMAL, bold=True, width=size)
        entries = []
        for place, (level, line) in enumerate(lines.groupby(answer.second, sort=False)):
            color, dash = palette[place % 3], dashes[place % 6]
            x = [levels.index(value) for value in line[answer.first]] if categorical else line[answer.first]
            panel.curve(np.asarray(x, dtype=float), line["Prevision"].to_numpy(dtype=float), color, 1.7, dash)
            entries.append((color, dash, show_level(level)))
        # La légende de chaque case donne les réglages du second facteur.
        x = x0
        name = shorten(f"{answer.second} :", theme.font, SMALL, size * 0.58)
        pen.text(x, y0 + high + 6, name, color=theme.ink_soft)
        x += stringWidth(name, theme.font, SMALL) + 5
        for color, dash, label in entries:
            label = shorten(label, theme.font, SMALL, max(10.0, x0 + size - x - 14))
            if x + 14 > x0 + size:
                break
            pen.line([(x, y0 + high + 8.5), (x + 9, y0 + high + 8.5)], color, 1.7, dash)
            pen.text(x + 11, y0 + high + 6, label, color=theme.ink_soft)
            x += 18 + stringWidth(label, theme.font, SMALL)
    return pen.drawing


# --- Étape 4 : surfaces de réponse -------------------------------------------------------------


def surface_grid(
    result: DOEModelResult, first: str, second: str, setting: dict[str, Any], size: int = 41
) -> np.ndarray:
    """Prévisions sur une grille : une ligne par valeur du second facteur."""
    across = np.linspace(*map(float, result.physical_domain(first)), size)
    upward = np.linspace(*map(float, result.physical_domain(second)), size)
    xx, yy = np.meshgrid(across, upward)
    frame = pd.DataFrame({name: setting[name] for name in result.factors}, index=range(xx.size))
    frame[first], frame[second] = xx.ravel(), yy.ravel()
    return result.predict_physical(frame)["mean"].to_numpy(dtype=float).reshape(xx.shape)


def ranked_pairs(
    result: DOEModelResult, active: Sequence[str], setting: dict[str, Any]
) -> list[tuple[str, str]]:
    """Paires de facteurs quantitatifs, de celle qui fait le plus varier la réponse à la moindre."""
    possible = [name for name in varied_factors(result) if name in result.quantitative_factors]
    wanted = [name for name in possible if name in active]
    wanted += [name for name in possible if name not in wanted][: max(0, 2 - len(wanted))]
    pairs = list(combinations(sorted(wanted, key=result.factors.index), 2))

    def spread(pair: tuple[str, str]) -> float:
        values = surface_grid(result, *pair, setting, 15)
        values = values[np.isfinite(values)]
        return float(np.ptp(values)) if len(values) else 0.0

    return sorted(pairs, key=spread, reverse=True)


def _band_levels(grids: Sequence[np.ndarray]) -> tuple[list[float], int]:
    values = np.concatenate([grid[np.isfinite(grid)].ravel() for grid in grids])
    if not len(values):
        return [0.0, 1.0], 0
    low, high = float(values.min()), float(values.max())
    if high - low <= 1e-9 * max(abs(high), 1.0):
        return [low - 0.5, low + 0.5], 1
    inside, decimals = ticks(low, high, 7)
    step = inside[1] - inside[0] if len(inside) > 1 else high - low
    if low < inside[0] - 1e-9 * step:
        inside.insert(0, inside[0] - step)
    if high > inside[-1] + 1e-9 * step:
        inside.append(inside[-1] + step)
    return inside, decimals


def _band_color(theme: ReportTheme, index: int, count: int) -> colors.Color:
    return theme.shade(index / max(count - 1, 1))


def _smooth(grid: np.ndarray, size: int) -> np.ndarray:
    """Agrandit une grille par interpolation, pour des limites de zones nettes."""
    source = np.linspace(0, 1, grid.shape[0])
    target = np.linspace(0, 1, size)
    wide = np.array([np.interp(target, source, line) for line in grid])
    return np.array([np.interp(target, source, column) for column in wide.T]).T


def _contour_map(
    pen: _Pen,
    box: tuple[float, float, float, float],
    result: DOEModelResult,
    pair: tuple[str, str],
    grid: np.ndarray,
    levels: list[float],
    best: dict[str, Any] | None,
) -> None:
    theme = pen.theme
    first, second = pair
    fine = _smooth(grid, 420)
    count = len(levels) - 1
    band = np.clip(np.digitize(np.nan_to_num(fine), levels) - 1, 0, count - 1)
    palette = np.array(
        [[round(255 * part) for part in _band_color(theme, index, count).rgb()] for index in range(count)],
        dtype=np.uint8,
    )
    pixels = palette[band]
    # Un trait clair sépare deux zones voisines.
    edge = np.zeros(band.shape, dtype=bool)
    edge[:, 1:] |= band[:, 1:] != band[:, :-1]
    edge[1:, :] |= band[1:, :] != band[:-1, :]
    pixels[edge] = 255
    pixels[~np.isfinite(fine)] = 255
    x, y, width, height = box
    pen.drawing.add(Image(x, y, width, height, Picture.fromarray(pixels[::-1])))
    panel = _Panel(
        pen,
        box,
        tuple(map(float, result.physical_domain(first))),
        tuple(map(float, result.physical_domain(second))),
    )
    panel.frame(
        x_name=with_unit(first, factor_unit(result, first)),
        y_name=with_unit(second, factor_unit(result, second)),
        grid=False,
    )
    tried = result.model_to_physical(result.clean_original[result.factors])[[first, second]]
    for a, b in tried.astype(float).drop_duplicates().itertuples(index=False):
        inside = (
            panel.x_range[0] - 1e-9 <= a <= panel.x_range[1] + 1e-9
            and panel.y_range[0] - 1e-9 <= b <= panel.y_range[1] + 1e-9
        )
        if inside:
            pen.dot(*panel.at(a, b), theme.ink, 1.9, 0.7)
    if best is not None:
        pen.dot(*panel.at(float(best[first]), float(best[second])), theme.accent, 4.6, 1.4)


def _surface_view(
    pen: _Pen,
    box: tuple[float, float, float, float],
    result: DOEModelResult,
    pair: tuple[str, str],
    grid: np.ndarray,
    levels: list[float],
    decimals: int,
    best: dict[str, Any] | None,
    best_value: float,
) -> None:
    """Surface en relief, vue depuis son coin le plus bas pour ne rien cacher."""
    theme = pen.theme
    x0, y0, width, height = box
    corners = {(0, 0): grid[0, 0], (1, 0): grid[0, -1], (0, 1): grid[-1, 0], (1, 1): grid[-1, -1]}
    front = min(corners, key=lambda corner: np.nan_to_num(corners[corner], nan=np.inf))
    # Après retournement, le coin de face est toujours à l'indice (0, 0).
    turned = grid[:, ::-1] if front[0] else grid
    turned = turned[::-1, :] if front[1] else turned
    size = turned.shape[0] - 1
    low, high = levels[0], levels[-1]
    half, depth = width / 2 - 14, height * 0.21
    rise = height - 2 * depth - 24
    base = y0 + 22

    def place(a: float, b: float, value: float) -> tuple[float, float]:
        level = (value - low) / (high - low)
        return x0 + width / 2 + (a - b) * half, base + (a + b) * depth + level * rise

    for a, b in ((0, 1), (1, 1), (1, 0)):
        pen.line([place(a, b, low), place(a, b, high)], theme.grid)
    floor = [place(a, b, low) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1), (0, 0))]
    pen.line(floor, theme.muted, 0.6)
    pen.line([place(0, 1, high), place(1, 1, high), place(1, 0, high)], theme.grid)
    count = len(levels) - 1
    for total in range(2 * size - 2, -1, -1):
        for i in range(max(0, total - size + 1), min(size - 1, total) + 1):
            j = total - i
            values = [turned[j, i], turned[j, i + 1], turned[j + 1, i + 1], turned[j + 1, i]]
            if not np.isfinite(values).all():
                continue
            spots = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            points = [place(a / size, b / size, value) for (a, b), value in zip(spots, values)]
            band = int(np.clip(np.digitize(np.mean(values), levels) - 1, 0, count - 1))
            pen.drawing.add(
                Polygon(
                    [value for point in points for value in point],
                    fillColor=_band_color(theme, band, count),
                    strokeColor=colors.white,
                    strokeWidth=0.25,
                    strokeLineJoin=1,
                )
            )
    if best is not None and np.isfinite(best_value):
        spot = []
        for name, reverse in zip(pair, front):
            start, end = map(float, result.physical_domain(name))
            share = (float(best[name]) - start) / (end - start)
            spot.append(1 - share if reverse else share)
        pen.dot(*place(*spot, float(np.clip(best_value, low, high))), theme.accent, 4.2, 1.3)
    for value in (low, high):
        x, y = place(0, 1, value)
        pen.text(
            x - 3,
            y + (4 if value == low else -2),
            _tick_text(value, decimals),
            color=theme.ink_soft,
            anchor="end",
        )
    for name, reverse, side in zip(pair, front, (1, -1)):
        start, end = map(float, result.physical_domain(name))
        near, far = (end, start) if reverse else (start, end)
        x, y = place(0, 0, low)
        pen.text(x + side * 10, y - 9, show_level(near), color=theme.ink_soft, anchor="middle")
        x, y = place(1, 0, low) if side == 1 else place(0, 1, low)
        pen.text(x - side * 4, y - 13, show_level(far), color=theme.ink_soft, anchor="middle")
        x, y = place(0.5, 0, low) if side == 1 else place(0, 0.5, low)
        pen.text(
            x + side * 10,
            y - 13,
            name,
            color=theme.ink_soft,
            anchor="start" if side == 1 else "end",
            width=half * 0.5 + (38 if side == 1 else 2),
        )


def surface_chart(
    result: DOEModelResult,
    pairs: Sequence[tuple[str, str]],
    setting: dict[str, Any],
    theme: ReportTheme,
    width: float,
    *,
    best: dict[str, Any] | None = None,
    unit: str = "",
) -> Drawing:
    """La paire principale en relief et vue de dessus, puis les autres vues de dessus."""
    grids = [surface_grid(result, *pair, setting) for pair in pairs]
    levels, decimals = _band_levels(grids)
    left, gap = 34.0, 28.0
    size = (width - 2 * left - gap) / 2
    main, other, header = 172.0, 128.0, 44.0
    others = list(zip(pairs, grids))[1:]
    rows = -(-len(others) // 2)
    pen = _Pen(width, header + main + 50 + rows * (other + 56), theme)

    top = pen.drawing.height
    pen.text(0, top - 9, with_unit(result.response, unit), size=NORMAL, bold=True, width=width * 0.3)
    count = len(levels) - 1
    start, cell = width * 0.33, width * 0.66 / count
    for index in range(count):
        color = "#" + _band_color(theme, index, count).hexval()[2:]
        pen.rect(start + index * cell, top - 12, cell - 1, 10, color)
    for index, level in enumerate(levels):
        pen.text(
            start + index * cell - 0.5,
            top - 21,
            _tick_text(level, decimals),
            color=theme.ink_soft,
            anchor="middle",
        )
    entries = [("dot", theme.ink, "réglages essayés")]
    if best is not None:
        entries.append(("dot", theme.accent, "réglage conseillé"))
    _legend(pen, 0, top - 35, entries)

    bottom = top - header - main - 22
    best_value = float(result.predict_physical(pd.DataFrame([setting])[result.factors])["mean"].iloc[0])
    _surface_view(
        pen,
        (0, bottom - 14, size + left, main + 26),
        result,
        pairs[0],
        grids[0][::2, ::2],
        levels,
        decimals,
        best,
        best_value,
    )
    _contour_map(pen, (2 * left + size + gap, bottom, size, main), result, pairs[0], grids[0], levels, best)
    for index, (pair, grid) in enumerate(others):
        row, column = divmod(index, 2)
        box = (left + column * (size + gap + left), bottom - (row + 1) * (other + 56) + 4, size, other)
        _contour_map(pen, box, result, pair, grid, levels, best)
    return pen.drawing


# --- Étape 5 : réglage optimal -----------------------------------------------------------------


def optimum_chart(
    models: dict[str, DOEModelResult],
    responses: Sequence[str],
    factors: Sequence[str],
    setting: dict[str, Any],
    theme: ReportTheme,
    width: float,
    *,
    goals: dict[str, ResponseGoal] | None = None,
    units: dict[str, str] | None = None,
) -> Drawing:
    """Ce que devient chaque réponse quand on s'écarte du réglage conseillé, un facteur à la fois."""
    goals, units = goals or {}, units or {}
    left, gap, high, header = 34.0, 22.0, 82.0, 30.0
    size = min((width - left - gap * (len(factors) - 1)) / len(factors), 180.0)
    row_height = high + 34
    pen = _Pen(width, header + row_height * len(responses) + 14, theme)
    top = pen.drawing.height
    for column, factor in enumerate(factors):
        x = left + column * (size + gap) + size / 2
        reference = next(iter(models.values()))
        pen.text(
            x,
            top - 9,
            with_unit(factor, factor_unit(reference, factor)),
            color=theme.ink_soft,
            anchor="middle",
            width=size,
        )
        pen.text(x, top - 21, show_level(setting[factor]), size=10, bold=True, anchor="middle", width=size)
    for row, response in enumerate(responses):
        result = models[response]
        curves = {factor: _along(result, factor, setting) for factor in factors if factor in result.factors}
        best = float(result.predict_physical(pd.DataFrame([setting])[result.factors])["mean"].iloc[0])
        goal = goals.get(response)
        values = [table["mean"].to_numpy(dtype=float) for table in curves.values()]
        limits = _padded(np.concatenate([*values, [best]]), 0.1)
        y0 = top - header - (row + 1) * row_height + 16
        name = f"{with_unit(response, units.get(response, ''))} : {measure_text(best, useful_digits(result.clean_original[response]))} prévu"
        pen.text(0, y0 + high + 5, name, size=NORMAL, bold=True, width=width * 0.6)
        marks = [mark for mark in goal.marks if limits[0] <= mark <= limits[1]] if goal is not None else []
        if marks:
            what = "limite demandée" if goal.goal == "range" else "valeur visée"
            pen.text(
                width,
                y0 + high + 5,
                f"pointillé : {what}, {' et '.join(french_number(mark, 4) for mark in marks)}",
                color=theme.ink_soft,
                anchor="end",
            )
        for column, factor in enumerate(factors):
            if factor not in curves:
                continue
            table = curves[factor]
            categorical = factor in result.categorical_factors
            levels = list(table[factor])
            x = np.arange(len(levels), dtype=float) if categorical else table[factor].to_numpy(dtype=float)
            x_range = (-0.5, len(levels) - 0.5) if categorical else (float(x[0]), float(x[-1]))
            labels = None
            if categorical:
                labels = [
                    (place, shorten(str(level), theme.font, SMALL, size / len(levels) - 2))
                    for place, level in enumerate(levels)
                ]
            panel = _Panel(pen, (left + column * (size + gap), y0, size, high), x_range, limits)
            panel.frame(x_ticks=labels, show_y=column == 0, y_count=4)
            for mark in marks:
                ends = [panel.at(place, mark) for place in x_range]
                pen.line(ends, theme.ink_soft, 0.9, [4, 3])
            chosen = float(levels.index(setting[factor])) if categorical else float(setting[factor])
            pen.line([panel.at(chosen, limits[0]), panel.at(chosen, limits[1])], theme.accent, 1.0)
            mean = table["mean"].to_numpy(dtype=float)
            if categorical:
                for place, value in enumerate(mean):
                    if np.isfinite(value):
                        pen.dot(*panel.at(place, value), theme.primary, 3.0)
            else:
                panel.curve(x, mean, theme.primary, 1.7)
            pen.dot(*panel.at(chosen, best), theme.accent, 3.8, 1.2)
    return pen.drawing


# --- Étape 6 : prédiction ----------------------------------------------------------------------


def prediction_chart(
    result: DOEModelResult,
    prediction: pd.Series,
    theme: ReportTheme,
    width: float,
    *,
    unit: str = "",
    goal: ResponseGoal | None = None,
    confirmation: ConfirmationAssessment | None = None,
) -> Drawing:
    """Prévision et ses deux marges, comparées aux mesures du plan et aux essais de confirmation."""
    measured = result.clean_original[result.response].to_numpy(dtype=float)
    low, high = float(prediction["obs_ci_lower"]), float(prediction["obs_ci_upper"])
    has_margin = np.isfinite([low, high]).all()
    extent = [*measured, float(prediction["mean"])]
    if has_margin:
        extent += [low, high]
    if confirmation is not None:
        extent.append(confirmation.observed_mean)
    marks = goal.marks if goal is not None else []
    extent += marks
    simulated = result.config.deterministic
    lines = 2 + (confirmation is not None)
    step, left = 23.0, 112.0
    pen = _Pen(width, 30 + step * lines + 14, theme)
    panel = _Panel(pen, (left, 26, width - left - 14, step * lines), _padded(np.array(extent), 0.05), (0, 1))
    positions, places = ticks(*panel.x_range, 8)
    for value in positions:
        x, _ = panel.at(value, 0)
        pen.line([(x, panel.y), (x, panel.y + panel.height)], theme.grid)
        pen.text(x, panel.y - 10, _tick_text(value, places), color=theme.ink_soft, anchor="middle")
    pen.text(
        left + panel.width / 2,
        panel.y - 21,
        with_unit(result.response, unit),
        color=theme.ink_soft,
        anchor="middle",
    )

    def height(index: int) -> float:
        return panel.y + panel.height - step * (index + 0.5)

    y = height(0)
    pen.text(left - 8, y - 2.6, "Mesures du plan", size=NORMAL, anchor="end")
    for value in measured:
        pen.dot(panel.at(value, 0)[0], y, theme.muted, 2.6)
    y = height(1)
    pen.text(left - 8, y - 2.6, "Prévision", size=NORMAL, anchor="end")
    if has_margin:
        start, end = panel.at(low, 0)[0], panel.at(high, 0)[0]
        pen.rect(start, y - 4, end - start, 8, theme.shade(0.3))
        inner = [panel.at(float(prediction[name]), 0)[0] for name in ("mean_ci_lower", "mean_ci_upper")]
        pen.rect(inner[0], y - 4, inner[1] - inner[0], 8, theme.primary)
    pen.dot(panel.at(float(prediction["mean"]), 0)[0], y, theme.brand, 4.2, 1.3)
    if confirmation is not None:
        y = height(2)
        label = "Calcul de vérification" if simulated else "Essai de confirmation" if confirmation.n == 1 else f"Moyenne de {confirmation.n} essais"
        pen.text(left - 8, y - 2.6, label, size=NORMAL, anchor="end", width=left - 8)
        x = panel.at(confirmation.observed_mean, 0)[0]
        pen.dot(x, y, theme.accent, 4.2, 1.3)
    for mark in marks:
        x = panel.at(mark, 0)[0]
        pen.line([(x, panel.y), (x, panel.y + panel.height + 3)], theme.ink_soft, 0.9, [4, 3])
        pen.text(
            min(max(x, left + 30), width - 40),
            panel.y + panel.height + 6,
            f"{'limite' if goal.goal == 'range' else 'visé'} : {french_number(mark, 4)}",
            color=theme.ink_soft,
            anchor="middle",
        )
    return pen.drawing
