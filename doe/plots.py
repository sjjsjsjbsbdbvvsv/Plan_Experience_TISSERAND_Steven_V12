from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from plotly import graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from .diagnostics import DiagnosticResult
from .interactions import CLEAR, InteractionPair
from .modeling import DOEModelResult, inverse_transform

BLUE = "#1769c2"
BLUE_DARK = "#0b4f9c"
ORANGE = "#ff7900"
RED = "#dc2626"
GREEN = "#2f9e44"
GRAY = "#64748b"
LIGHT_GRAY = "#e5e7eb"
TEXT = "#111827"


def _base_layout(title: str, *, height: int = 520) -> dict[str, Any]:
    return {
        "title": {"text": title, "x": 0.02, "xanchor": "left", "font": {"size": 25, "color": TEXT}},
        "height": height,
        "paper_bgcolor": "white",
        "plot_bgcolor": "white",
        "font": {"family": "Arial, sans-serif", "size": 14, "color": TEXT},
        "margin": {"l": 72, "r": 38, "t": 84, "b": 68},
        "hoverlabel": {"bgcolor": "white", "font": {"color": TEXT}},
    }


def _style_axes(figure: go.Figure) -> None:
    figure.update_xaxes(
        showline=True,
        linecolor=TEXT,
        linewidth=1,
        gridcolor=LIGHT_GRAY,
        griddash="dot",
        zeroline=False,
        ticks="outside",
    )
    figure.update_yaxes(
        showline=True,
        linecolor=TEXT,
        linewidth=1,
        gridcolor=LIGHT_GRAY,
        griddash="dot",
        zeroline=False,
        ticks="outside",
    )


def residuals_four_in_one(
    result: DOEModelResult,
    diagnostic: DiagnosticResult | None = None,
) -> go.Figure:
    model = result.model
    if float(model.df_resid) <= 0:
        figure = go.Figure()
        figure.add_annotation(
            text=(
                "Graphiques des résidus indisponibles<br>"
                "Le modèle est saturé : ajoutez des répétitions ou retirez des termes."
            ),
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"size": 20, "color": RED},
        )
        figure.update_layout(**_base_layout("Graphiques des résidus", height=520))
        return figure

    # Même résidu standardisé que les tableaux et Minitab : il tient compte du poids de chaque essai.
    raw_residuals = np.asarray(model.resid, dtype=float)
    scale = float(np.sqrt(model.mse_resid)) if model.mse_resid > 0 else 1.0
    room = 1 - np.sum(np.linalg.qr(np.asarray(model.model.exog, dtype=float))[0] ** 2, axis=1)
    usable = room > 1e-8
    residuals = raw_residuals[usable] / (scale * np.sqrt(room[usable]))
    fitted = np.asarray(model.fittedvalues, dtype=float)[usable]
    order = np.arange(1, len(raw_residuals) + 1)[usable]
    sorted_residuals = np.sort(residuals)
    probabilities = (np.arange(1, len(residuals) + 1) - 0.5) / len(residuals)
    theoretical = stats.norm.ppf(probabilities)
    slope, intercept = np.polyfit(theoretical, sorted_residuals, 1)

    figure = make_subplots(
        rows=2,
        cols=2,
        horizontal_spacing=0.12,
        vertical_spacing=0.18,
        subplot_titles=(
            "1. Droite de Henry",
            "2. Histogramme des résidus",
            "3. Résidus en fonction des valeurs ajustées",
            "4. Résidus en fonction de l'ordre",
        ),
    )
    figure.add_trace(
        go.Scatter(
            x=theoretical,
            y=sorted_residuals,
            mode="markers",
            marker={"color": BLUE, "size": 7},
            hovertemplate="Quantile=%{x:.3f}<br>Résidu standardisé=%{y:.3f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=theoretical,
            y=slope * theoretical + intercept,
            mode="lines",
            line={"color": RED, "dash": "dash", "width": 2},
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Histogram(
            x=residuals,
            marker={"color": BLUE, "line": {"color": BLUE_DARK, "width": 1}},
            nbinsx=max(5, min(12, int(np.sqrt(len(residuals)) * 2))),
            hovertemplate="Résidu=%{x:.3f}<br>Effectif=%{y}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    figure.add_trace(
        go.Scatter(
            x=fitted,
            y=residuals,
            mode="markers",
            marker={"color": BLUE, "size": 8},
            text=order,
            hovertemplate="Essai %{text}<br>Ajusté=%{x:.5g}<br>Résidu standardisé=%{y:.3f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    figure.add_hline(y=0, row=2, col=1, line_dash="dash", line_color=GRAY)
    figure.add_trace(
        go.Scatter(
            x=order,
            y=residuals,
            mode="markers",
            marker={"color": BLUE, "size": 8},
            hovertemplate="Ordre=%{x}<br>Résidu standardisé=%{y:.3f}<extra></extra>",
        ),
        row=2,
        col=2,
    )
    figure.add_hline(y=0, row=2, col=2, line_dash="dash", line_color=GRAY)

    figure.update_xaxes(title_text="Quantiles théoriques", row=1, col=1)
    figure.update_yaxes(title_text="Résidus standardisés", row=1, col=1)
    figure.update_xaxes(title_text="Résidus standardisés", row=1, col=2)
    figure.update_yaxes(title_text="Fréquence", row=1, col=2)
    figure.update_xaxes(title_text="Valeurs ajustées", row=2, col=1)
    figure.update_yaxes(title_text="Résidus standardisés", row=2, col=1)
    figure.update_xaxes(title_text="Ordre d'observation", row=2, col=2)
    figure.update_yaxes(title_text="Résidus standardisés", row=2, col=2)
    figure.update_layout(**_base_layout("Graphiques des résidus", height=760), showlegend=False, bargap=0.05)
    _style_axes(figure)

    status = diagnostic.status if diagnostic else "Diagnostics calculés"
    color = GREEN if status == "Modèle acceptable" else ORANGE if status == "Précautions nécessaires" else RED
    figure.add_annotation(
        text=f"● {status}",
        x=0.99,
        y=1.12,
        xref="paper",
        yref="paper",
        xanchor="right",
        showarrow=False,
        font={"size": 16, "color": color},
        bgcolor="#f8fafc",
        bordercolor=color,
        borderwidth=1,
        borderpad=7,
    )
    return figure


def _raw_pareto(effects: pd.DataFrame, margin: float | None) -> go.Figure:
    """Pareto des effets bruts, avec la marge d'erreur de Lenth si elle existe."""
    table = effects.iloc[::-1]
    figure = go.Figure(
        go.Bar(
            x=table["Effet"].abs(),
            y=table["Terme"],
            orientation="h",
            marker={"color": BLUE},
            text=table["Effet"].abs().map(lambda value: f"{value:.3g}"),
            textposition="outside",
            cliponaxis=False,
            hovertemplate="Terme=%{y}<br>Effet=%{x:.4g}<extra></extra>",
        )
    )
    if margin is not None:
        figure.add_vline(x=margin, line_dash="dash", line_color=RED, line_width=2)
        figure.add_annotation(
            x=margin,
            y=1.08,
            xref="x",
            yref="paper",
            text="Seuil de Lenth",
            showarrow=False,
            font={"color": RED, "size": 14},
        )
    figure.update_layout(
        **_base_layout("Diagramme de Pareto des effets", height=max(450, 38 * len(table) + 190)),
        xaxis_title="Effet absolu",
        yaxis_title="Effets",
        showlegend=False,
    )
    _style_axes(figure)
    figure.update_yaxes(automargin=True)
    return figure


def pareto_standardized_effects(result: DOEModelResult, alpha: float = 0.05) -> go.Figure:
    table = result.coefficients.copy()
    table = table[table["Terme"] != "Intercept"]
    if result.lenth is not None:
        return _raw_pareto(result.lenth.effects, result.lenth.margin)
    if result.config.deterministic:
        effects = table.rename(columns={"Effet_2xCoef": "Effet"})
        return _raw_pareto(effects.sort_values("Effet", key=abs, ascending=False), None)
    # Avec un facteur difficile à changer, chaque effet est ramené à un même seuil.
    table["Abs_t"] = table["Effet_standardise"].abs()
    table = table[np.isfinite(table["Abs_t"])].sort_values("Abs_t", ascending=True)
    df_resid = float(result.model.df_resid)
    threshold = stats.t.ppf(1 - alpha / 2, df_resid) if df_resid > 0 else np.nan

    if table.empty:
        figure = go.Figure()
        figure.add_annotation(
            text="Effets standardisés indisponibles : aucun degré de liberté résiduel.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"size": 18, "color": RED},
        )
        figure.update_layout(**_base_layout("Diagramme de Pareto des effets standardisés", height=440))
        return figure

    figure = go.Figure(
        go.Bar(
            x=table["Abs_t"],
            y=table["Terme"],
            orientation="h",
            marker={"color": BLUE},
            text=table["Abs_t"].map(lambda value: f"{value:.2f}"),
            textposition="outside",
            cliponaxis=False,
            customdata=np.column_stack([table["Coefficient"], table["p"]]),
            hovertemplate=(
                "Terme=%{y}<br>Effet standardisé=%{x:.3f}<br>Coefficient=%{customdata[0]:.5g}"
                "<br>p=%{customdata[1]:.4g}<extra></extra>"
            ),
        )
    )
    if np.isfinite(threshold):
        figure.add_vline(x=threshold, line_dash="dash", line_color=RED, line_width=2)
        figure.add_annotation(
            x=threshold,
            y=1.08,
            xref="x",
            yref="paper",
            text="Seuil de significativité",
            showarrow=False,
            font={"color": RED, "size": 14},
        )
        significant_count = int((table["Abs_t"] > threshold).sum())
        figure.add_annotation(
            x=0.99,
            y=1.08,
            xref="paper",
            yref="paper",
            xanchor="right",
            text=f"ⓘ {significant_count} effet(s) au-delà du seuil",
            showarrow=False,
            bgcolor="#eff6ff",
            bordercolor=BLUE,
            borderwidth=1,
            borderpad=7,
            font={"color": BLUE_DARK},
        )
    figure.update_layout(
        **_base_layout(
            "Diagramme de Pareto des effets standardisés",
            height=max(450, 38 * len(table) + 190),
        ),
        xaxis_title="Effet standardisé |t|",
        yaxis_title="Effets",
        showlegend=False,
    )
    _style_axes(figure)
    figure.update_yaxes(automargin=True)
    return figure


def normal_plot_standardized_effects(result: DOEModelResult) -> go.Figure:
    table = result.coefficients[result.coefficients["Terme"] != "Intercept"].copy()
    table = table[np.isfinite(table["Effet_standardise"])].sort_values("Effet_standardise")
    n = len(table)
    figure = go.Figure()
    if n == 0:
        figure.add_annotation(
            text="Droite normale indisponible : les effets standardisés ne sont pas estimables.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"size": 18, "color": RED},
        )
    else:
        probabilities = (np.arange(1, n + 1) - 0.5) / n
        theoretical = stats.norm.ppf(probabilities)
        observed = table["Effet_standardise"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(theoretical, observed, 1) if n >= 2 else (1.0, 0.0)
        figure.add_trace(
            go.Scatter(
                x=theoretical,
                y=observed,
                mode="markers+text",
                marker={"color": BLUE, "size": 9},
                text=table["Terme"],
                textposition="top center",
                customdata=np.column_stack([table["p"], table["Coefficient"]]),
                hovertemplate=(
                    "%{text}<br>Effet standardisé=%{y:.3f}<br>p=%{customdata[0]:.4g}"
                    "<br>Coefficient=%{customdata[1]:.5g}<extra></extra>"
                ),
            )
        )
        figure.add_trace(
            go.Scatter(
                x=theoretical,
                y=slope * theoretical + intercept,
                mode="lines",
                line={"color": RED, "dash": "dash"},
                hoverinfo="skip",
            )
        )
    figure.update_layout(
        **_base_layout("Droite normale des effets standardisés signés", height=530),
        xaxis_title="Quantiles normaux théoriques",
        yaxis_title="Effet standardisé signé",
        showlegend=False,
    )
    _style_axes(figure)
    return figure


def observed_vs_predicted(result: DOEModelResult) -> go.Figure:
    observed = inverse_transform(result.model.model.endog, result.transform)
    predicted = inverse_transform(result.model.fittedvalues, result.transform)
    minimum = float(min(np.min(observed), np.min(predicted)))
    maximum = float(max(np.max(observed), np.max(predicted)))
    padding = max((maximum - minimum) * 0.04, 1e-6)
    minimum -= padding
    maximum += padding
    r2 = result.fit_statistics.get("R2", np.nan)
    r2_pred = result.fit_statistics.get("R2_predit", np.nan)
    r2_pred_text = f"{r2_pred:.3f}" if np.isfinite(r2_pred) else "non estimable"

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=predicted,
            y=observed,
            mode="markers",
            marker={"color": BLUE, "size": 10},
            text=np.arange(1, len(observed) + 1),
            hovertemplate="Essai %{text}<br>Prédit=%{x:.5g}<br>Observé=%{y:.5g}<extra></extra>",
            name="Données",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[minimum, maximum],
            y=[minimum, maximum],
            mode="lines",
            line={"color": ORANGE, "width": 2},
            name="Ligne idéale",
        )
    )
    figure.add_annotation(
        x=0.98,
        y=0.05,
        xref="paper",
        yref="paper",
        xanchor="right",
        yanchor="bottom",
        align="left",
        text=f"<b>R² = {r2:.3f}</b><br><b>R² prédit = {r2_pred_text}</b>",
        showarrow=False,
        bgcolor="white",
        bordercolor=LIGHT_GRAY,
        borderwidth=1,
        borderpad=10,
        font={"color": BLUE_DARK, "size": 15},
    )
    figure.update_layout(
        **_base_layout("Valeurs observées vs valeurs prédites", height=560),
        xaxis_title="Valeurs prédites",
        yaxis_title="Valeurs observées",
        legend={"orientation": "h", "x": 0.02, "y": 1.04},
    )
    figure.update_xaxes(range=[minimum, maximum])
    figure.update_yaxes(range=[minimum, maximum], scaleanchor="x", scaleratio=1)
    _style_axes(figure)
    return figure


def influence_plot(result: DOEModelResult, diagnostics: DiagnosticResult) -> go.Figure:
    table = diagnostics.influence
    required = {"Levier", "Residu_standardise", "Cook_D", "DFFITS", "Alerte_globale"}
    if not diagnostics.available or not required.issubset(table.columns):
        figure = go.Figure()
        figure.add_annotation(
            text="Diagnostics d'influence indisponibles pour ce modèle.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"size": 18, "color": RED},
        )
        figure.update_layout(**_base_layout("Observations influentes", height=460))
        return figure

    sizes = 10 + 48 * np.sqrt(np.maximum(table["Cook_D"].fillna(0), 0))
    colors = np.where(table["Alerte_globale"], RED, BLUE)
    figure = go.Figure(
        go.Scatter(
            x=table["Levier"],
            y=table["Residu_standardise"],
            mode="markers+text",
            text=np.where(table["Alerte_globale"], table["Observation"].astype(str), ""),
            textposition="top center",
            marker={"size": sizes, "color": colors, "sizemode": "diameter", "opacity": 0.85},
            customdata=np.column_stack(
                [table["Observation"], table["Cook_D"], table["DFFITS"], table["Alerte_globale"]]
            ),
            hovertemplate=(
                "Observation=%{customdata[0]}<br>Levier=%{x:.4f}<br>Résidu standardisé=%{y:.3f}"
                "<br>Cook D=%{customdata[1]:.4f}<br>DFFITS=%{customdata[2]:.3f}"
                "<br>Alerte=%{customdata[3]}<extra></extra>"
            ),
        )
    )
    figure.add_hline(y=2, line_dash="dash", line_color=RED)
    figure.add_hline(y=-2, line_dash="dash", line_color=RED)
    figure.add_vline(x=diagnostics.thresholds["levier"], line_dash="dash", line_color=ORANGE)
    figure.update_layout(
        **_base_layout("Résidus standardisés, leviers et distance de Cook", height=540),
        xaxis_title="Levier",
        yaxis_title="Résidu standardisé",
        showlegend=False,
    )
    _style_axes(figure)
    return figure


def _split_plot_margin(
    result: DOEModelResult,
    data: pd.DataFrame,
    factor: str,
    summary: pd.DataFrame,
    confidence: float,
) -> pd.Series:
    """Marge de chaque moyenne, avec l'erreur qui sert à comparer les niveaux de ce facteur."""
    errors = result.split_plot
    variance = errors.run_variance / summary["count"].clip(lower=1)
    freedom = errors.sub_df
    if factor in result.config.hard_factors:
        # Les essais d'un même groupe partagent un seul réglage du facteur difficile.
        plots = data.groupby(factor)[result.config.whole_plot_column]
        weights = plots.apply(lambda values: float((values.value_counts(normalize=True) ** 2).sum()))
        variance = variance + errors.plot_variance * weights.reindex(summary[factor]).to_numpy()
        freedom = errors.whole_df
    if freedom <= 0:
        return pd.Series(np.nan, index=summary.index)
    return stats.t.ppf(0.5 + confidence / 2, freedom) * np.sqrt(variance)


def main_effects_plot(
    data: pd.DataFrame,
    factors: list[str],
    response: str,
    confidence: float = 0.95,
    model_result: DOEModelResult | None = None,
) -> go.Figure:
    columns = min(4, max(1, len(factors)))
    rows = int(np.ceil(len(factors) / columns))
    figure = make_subplots(
        rows=rows,
        cols=columns,
        subplot_titles=factors,
        horizontal_spacing=0.04,
        vertical_spacing=0.20,
    )
    global_mean = float(pd.to_numeric(data[response], errors="coerce").mean())
    if model_result is not None and float(model_result.model.df_resid) > 0:
        critical = stats.t.ppf(0.5 + confidence / 2, float(model_result.model.df_resid))
        pooled_mse = float(model_result.model.mse_resid)
    else:
        critical = stats.norm.ppf(0.5 + confidence / 2)
        pooled_mse = np.nan
    errors = model_result.split_plot if model_result is not None else None

    for index, factor in enumerate(factors):
        row = index // columns + 1
        column = index % columns + 1
        summary = (
            data.assign(**{response: pd.to_numeric(data[response], errors="coerce")})
            .groupby(factor, dropna=False)[response]
            .agg(["mean", "std", "count"])
            .reset_index()
        )
        if errors is not None:
            summary["ci"] = _split_plot_margin(
                model_result, data.dropna(subset=[response]), factor, summary, confidence
            )
        elif np.isfinite(pooled_mse):
            summary["ci"] = critical * np.sqrt(pooled_mse / summary["count"].clip(lower=1))
        else:
            summary["ci"] = critical * summary["std"] / np.sqrt(summary["count"].clip(lower=1))
        # Un calcul n'a pas de hasard : aucune barre d'incertitude à montrer.
        simulated = model_result is not None and model_result.config.deterministic
        figure.add_trace(
            go.Scatter(
                x=summary[factor].astype(str),
                y=summary["mean"],
                error_y={"type": "data", "array": summary["ci"], "visible": not simulated, "color": GRAY},
                mode="lines+markers",
                line={"color": BLUE, "width": 2},
                marker={"color": ORANGE, "size": 10, "line": {"color": "#b45309", "width": 1}},
                name=factor,
                hovertemplate=(
                    f"{factor}=%{{x}}<br>Moyenne=%{{y:.5g}}<br>IC≈±%{{error_y.array:.3g}}<extra></extra>"
                ),
            ),
            row=row,
            col=column,
        )
        figure.add_hline(y=global_mean, row=row, col=column, line_dash="dash", line_color=BLUE)
        figure.update_xaxes(title_text="Niveau", row=row, col=column)
        figure.update_yaxes(title_text=f"{response}", row=row, col=column)

    figure.update_layout(
        **_base_layout(f"Effets principaux — {response}", height=max(470, 360 * rows)),
        showlegend=False,
    )
    figure.add_annotation(
        text=f"Moyenne globale : {global_mean:.5g}",
        x=1,
        y=-0.13,
        xref="paper",
        yref="paper",
        xanchor="right",
        showarrow=False,
        font={"color": BLUE_DARK, "size": 14},
    )
    figure.add_annotation(
        text="Pente forte = effet important",
        x=0.5,
        y=-0.13,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"color": GRAY, "size": 13},
    )
    _style_axes(figure)
    return figure


def interaction_plot(data: pd.DataFrame, factor_x: str, trace_factor: str, response: str) -> go.Figure:
    summary = (
        data.assign(**{response: pd.to_numeric(data[response], errors="coerce")})
        .groupby([factor_x, trace_factor], dropna=False)[response]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary["se"] = summary["std"] / np.sqrt(summary["count"].clip(lower=1))
    palette = [BLUE, ORANGE, GREEN, RED, GRAY]
    figure = go.Figure()
    for index, (level, subset) in enumerate(summary.groupby(trace_factor, dropna=False)):
        subset = subset.sort_values(factor_x)
        figure.add_trace(
            go.Scatter(
                x=subset[factor_x].astype(str),
                y=subset["mean"],
                error_y={"type": "data", "array": 1.96 * subset["se"], "visible": True},
                mode="lines+markers",
                line={"color": palette[index % len(palette)], "width": 3},
                marker={"size": 11, "color": palette[index % len(palette)]},
                name=f"{trace_factor} = {level}",
            )
        )
    figure.add_annotation(
        text="ⓘ Lignes non parallèles = interaction à examiner",
        x=0.99,
        y=0.05,
        xref="paper",
        yref="paper",
        xanchor="right",
        showarrow=False,
        bgcolor="#eff6ff",
        bordercolor=BLUE,
        borderwidth=1,
        borderpad=8,
        font={"color": BLUE_DARK},
    )
    interaction_layout = _base_layout("Diagramme des interactions", height=550)
    interaction_layout["margin"] = {"l": 75, "r": 220, "t": 85, "b": 70}
    interaction_layout.update(
        {
            "xaxis_title": factor_x,
            "yaxis_title": response,
            "legend": {"title": {"text": trace_factor}, "x": 1.02, "y": 0.95},
        }
    )
    figure.update_layout(**interaction_layout)
    _style_axes(figure)
    return figure


def interaction_matrix(answers: list[InteractionPair], response: str) -> go.Figure:
    """Une case par paire de facteurs. Seules les interactions nettes restent en couleur."""
    columns = min(3, len(answers))
    rows = -(-len(answers) // columns)
    figure = make_subplots(
        rows=rows,
        cols=columns,
        subplot_titles=[
            f"<b>{answer.first} × {answer.second}</b><br>{answer.status}" for answer in answers
        ],
        horizontal_spacing=0.09,
        vertical_spacing=min(0.2, 0.42 / rows),
    )
    values = [answer.lines["Prevision"] for answer in answers if answer.lines is not None]
    limits = None
    if values:
        # La même échelle partout permet de comparer les pentes d'une case à l'autre.
        low, high = min(map(min, values)), max(map(max, values))
        margin = 0.08 * (high - low) or 1.0
        limits = [low - margin, high + margin]
    for index, answer in enumerate(answers):
        row, column = index // columns + 1, index % columns + 1
        clear = answer.status == CLEAR
        if not clear:
            figure.add_shape(
                type="rect",
                x0=0,
                x1=1,
                y0=0,
                y1=1,
                xref="x domain",
                yref="y domain",
                fillcolor=LIGHT_GRAY,
                line_width=0,
                layer="below",
                row=row,
                col=column,
            )
        figure.update_yaxes(range=limits, row=row, col=column)
        figure.update_xaxes(title_text=answer.first, row=row, col=column)
        if column == 1:
            figure.update_yaxes(title_text=response, row=row, col=column)
        if answer.lines is None:
            # Aucune droite : une pente tracée ici serait prise pour un résultat.
            figure.add_trace(
                go.Scatter(
                    x=[0.5],
                    y=[sum(limits) / 2 if limits else 0.5],
                    mode="text",
                    text=["?"],
                    textfont={"size": 40, "color": GRAY},
                    hovertext=answer.message,
                    hoverinfo="text",
                    showlegend=False,
                ),
                row=row,
                col=column,
            )
            figure.update_xaxes(range=[0, 1], showticklabels=False, row=row, col=column)
            figure.update_yaxes(showticklabels=False, row=row, col=column)
            continue
        palette = [BLUE, ORANGE, GREEN, RED] if clear else [GRAY, "#94a3b8", "#475569", "#a8b2c1"]
        ends = answer.lines.groupby(answer.second, sort=False)["Prevision"].last()
        for position, (level, line) in enumerate(answer.lines.groupby(answer.second, sort=False)):
            label = f"{level:g}" if isinstance(level, float) else str(level)
            figure.add_trace(
                go.Scatter(
                    x=line[answer.first],
                    y=line["Prevision"],
                    mode="lines+text",
                    line={"color": palette[position % len(palette)], "width": 3 if clear else 2},
                    text=[""] * (len(line) - 1) + [label],
                    # Les étiquettes s'écartent l'une de l'autre quand deux droites se rejoignent.
                    textposition="bottom left" if ends[level] == ends.min() else "top left",
                    textfont={"color": palette[position % len(palette)], "size": 12},
                    hovertemplate=(
                        f"{answer.first}=%{{x}}<br>{answer.second}={label}"
                        f"<br>{response}=%{{y:.4g}}<extra></extra>"
                    ),
                    showlegend=False,
                ),
                row=row,
                col=column,
            )
    title = "Quels facteurs interagissent ?"
    if values:
        title += (
            "<br><span style='font-size:14px'>Au bout de chaque droite : le réglage du second facteur</span>"
        )
    layout = _base_layout(title, height=130 + 330 * rows)
    layout["margin"] = {"l": 72, "r": 38, "t": 140, "b": 68}
    layout["title"].update({"y": 1 - 36 / layout["height"], "yanchor": "top"})
    figure.update_layout(**layout)
    figure.update_annotations(font_size=14)
    _style_axes(figure)
    return figure


def _default_hold_values(result: DOEModelResult) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for factor in result.factors:
        metadata = result.factor_metadata.get(factor, {})
        if factor in result.categorical_factors:
            levels = list(metadata.get("levels") or [])
            if levels:
                values[factor] = levels[0]
            else:
                values[factor] = result.clean_original[factor].mode(dropna=True).iloc[0]
        else:
            if metadata:
                low = float(metadata.get("low"))
                high = float(metadata.get("high"))
                values[factor] = float(metadata.get("center", (low + high) / 2.0))
            else:
                values[factor] = float(result.clean_original[factor].median())
    return values


def response_surface(
    result: DOEModelResult,
    factor_x: str,
    factor_y: str,
    *,
    hold_values: dict[str, Any] | None = None,
    resolution: int = 45,
    recommended_point: dict[str, Any] | None = None,
) -> tuple[go.Figure, go.Figure, pd.DataFrame]:
    if factor_x == factor_y:
        raise ValueError("Sélectionnez deux facteurs différents.")
    if factor_x not in result.quantitative_factors or factor_y not in result.quantitative_factors:
        raise ValueError("Les surfaces nécessitent deux facteurs quantitatifs.")

    defaults = _default_hold_values(result)
    if hold_values:
        defaults.update(hold_values)
    x_min, x_max = result.physical_domain(factor_x)
    y_min, y_max = result.physical_domain(factor_y)
    x_values = np.linspace(float(x_min), float(x_max), resolution)
    y_values = np.linspace(float(y_min), float(y_max), resolution)
    xx, yy = np.meshgrid(x_values, y_values)
    frame = pd.DataFrame({factor: defaults[factor] for factor in result.factors}, index=range(xx.size))
    frame[factor_x] = xx.ravel()
    frame[factor_y] = yy.ravel()
    predicted = result.predict_physical(frame)["mean"].to_numpy().reshape(xx.shape)

    surface = go.Figure(
        go.Surface(
            x=xx,
            y=yy,
            z=predicted,
            colorscale="Viridis",
            colorbar={"title": result.response},
            hovertemplate=(
                f"{factor_x}=%{{x:.5g}}<br>{factor_y}=%{{y:.5g}}<br>Prévision=%{{z:.5g}}<extra></extra>"
            ),
        )
    )
    contour = go.Figure(
        go.Contour(
            x=x_values,
            y=y_values,
            z=predicted,
            colorscale="Viridis",
            contours={"coloring": "heatmap", "showlabels": True},
            colorbar={"title": result.response},
            hovertemplate=(
                f"{factor_x}=%{{x:.5g}}<br>{factor_y}=%{{y:.5g}}<br>Prévision=%{{z:.5g}}<extra></extra>"
            ),
        )
    )

    if recommended_point is not None and factor_x in recommended_point and factor_y in recommended_point:
        point_frame = pd.DataFrame(
            [{factor: recommended_point.get(factor, defaults[factor]) for factor in result.factors}]
        )
        z_value = float(result.predict_physical(point_frame)["mean"].iloc[0])
        px = float(recommended_point[factor_x])
        py = float(recommended_point[factor_y])
        surface.add_trace(
            go.Scatter3d(
                x=[px],
                y=[py],
                z=[z_value],
                mode="markers+text",
                marker={"color": RED, "size": 7, "line": {"color": "white", "width": 2}},
                text=["Réglage recommandé"],
                textposition="top center",
                name="Réglage recommandé",
            )
        )
        contour.add_trace(
            go.Scatter(
                x=[px],
                y=[py],
                mode="markers+text",
                marker={"color": RED, "size": 14, "line": {"color": "white", "width": 2}},
                text=["Zone recommandée"],
                textposition="middle right",
                name="Réglage recommandé",
            )
        )
        contour.add_annotation(
            text=f"Réglage recommandé : {factor_x}={px:.5g} / {factor_y}={py:.5g}",
            x=0,
            y=-0.18,
            xref="paper",
            yref="paper",
            xanchor="left",
            showarrow=False,
            font={"color": BLUE_DARK, "size": 15},
        )

    surface_layout = _base_layout(f"Surface de réponse — {result.response}", height=680)
    surface_layout["margin"] = {"l": 20, "r": 20, "t": 80, "b": 30}
    surface_layout.update(
        {
            "scene": {
                "xaxis_title": factor_x,
                "yaxis_title": factor_y,
                "zaxis_title": result.response,
                "bgcolor": "white",
                "xaxis": {"gridcolor": LIGHT_GRAY},
                "yaxis": {"gridcolor": LIGHT_GRAY},
                "zaxis": {"gridcolor": LIGHT_GRAY},
            },
            "showlegend": False,
        }
    )
    surface.update_layout(**surface_layout)
    contour_layout = _base_layout(f"Courbes de niveau — {result.response}", height=600)
    contour_layout["margin"] = {"l": 75, "r": 100, "t": 82, "b": 100}
    contour_layout.update(
        {
            "xaxis_title": factor_x,
            "yaxis_title": factor_y,
            "showlegend": False,
        }
    )
    contour.update_layout(**contour_layout)
    _style_axes(contour)
    grid = frame.copy()
    grid["Prediction"] = predicted.ravel()
    return surface, contour, grid
