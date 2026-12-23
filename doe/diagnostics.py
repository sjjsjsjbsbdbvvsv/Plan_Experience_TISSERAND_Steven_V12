from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera

from .modeling import DOEModelResult


@dataclass(slots=True)
class DiagnosticResult:
    tests: pd.DataFrame
    influence: pd.DataFrame
    vif: pd.DataFrame
    messages: list[str] = field(default_factory=list)
    thresholds: dict[str, float] = field(default_factory=dict)
    available: bool = True
    status: str = "À vérifier"


def _safe_test(name: str, statistic: float, p_value: float | None, conclusion: str) -> dict[str, Any]:
    return {
        "Test": name,
        "Statistique": statistic,
        "p": p_value,
        "Conclusion": conclusion,
    }


def _small_sample_checks(
    residuals: np.ndarray, exog: np.ndarray, fitted: np.ndarray, draws: int = 2000
) -> tuple[float, float, float, float] | None:
    """Variance constante et indépendance, avec des valeurs p justes même sur un petit plan.

    Les seuils habituels supposent beaucoup d'essais. Dans un plan d'expérience, le modèle prend
    une bonne part des essais et lie les résidus entre eux : ces seuils alertent alors à tort.
    On compare donc aux résidus que donnerait ce même plan avec un hasard ordinaire.
    """
    n = len(residuals)
    if not np.isfinite(residuals).all() or np.std(residuals) <= 1e-14:
        return None
    basis = np.linalg.svd(exog, full_matrices=False)
    space = basis[0][:, basis[1] > 1e-10 * basis[1][0]]
    noise = np.random.default_rng(20130).normal(size=(draws, n))
    noise -= noise @ space @ space.T
    trend = fitted - fitted.mean()
    size = float(trend @ trend)

    def spread(values: np.ndarray) -> np.ndarray:
        squares = values**2
        squares = squares - squares.mean(axis=1, keepdims=True)
        return n * (squares @ trend) ** 2 / (size * np.maximum((squares**2).sum(axis=1), 1e-300))

    def order(values: np.ndarray) -> np.ndarray:
        return (np.diff(values, axis=1) ** 2).sum(axis=1) / (values**2).sum(axis=1)

    seen = residuals[None, :]
    dw = float(order(seen)[0])
    usual = order(noise)
    dw_p = min(1.0, 2 * (1 + min((usual <= dw).sum(), (usual >= dw).sum())) / (draws + 1))
    if size <= 1e-12 * max(float(fitted @ fitted), 1e-300):
        return np.nan, np.nan, dw, dw_p
    seen_spread = float(spread(seen)[0])
    spread_p = (1 + (spread(noise) >= seen_spread).sum()) / (draws + 1)
    return seen_spread, float(spread_p), dw, dw_p


def compute_diagnostics(result: DOEModelResult, alpha: float = 0.05) -> DiagnosticResult:
    # Avec un facteur difficile à changer, les essais d'un même groupe partagent un décalage :
    # on juge chaque essai par rapport à son groupe, sinon ce décalage passerait pour une dérive.
    model = result.error_model if result.error_model is not None else result.model
    residuals = np.asarray(model.resid, dtype=float)
    fitted = np.asarray(model.fittedvalues, dtype=float)
    n = len(residuals)
    messages: list[str] = []
    rows: list[dict[str, Any]] = []

    exog = np.asarray(result.model.model.exog, dtype=float)
    p = np.asarray(model.model.exog).shape[1]
    names = result.coefficients["Terme"].tolist()
    vif_rows = []
    for index, name in enumerate(names):
        # Sans constante, le FIV d'un plan de mélange n'a pas la signification habituelle.
        if name == "Intercept" or result.config.mixture_factors:
            continue
        try:
            vif_value = float(variance_inflation_factor(exog, index))
        except Exception:
            vif_value = np.inf
        vif_rows.append({"Terme": name, "FIV": vif_value})
        if vif_value > 10:
            messages.append(
                f"Le terme '{name}' présente un FIV supérieur à 10. Le modèle est fortement colinéaire ou aliasé."
            )
    vif = pd.DataFrame(vif_rows)

    if float(model.df_resid) <= 0:
        messages.insert(
            0,
            "Diagnostics indisponibles : le modèle est saturé. Ajoutez des répétitions ou retirez des termes avant d'évaluer les résidus.",
        )
        influence_table = pd.DataFrame(
            {
                "Observation": np.arange(1, n + 1),
                "Valeur_observee": np.asarray(model.model.endog, dtype=float),
                "Valeur_ajustee": fitted,
                "Residu": residuals,
            }
        )
        return DiagnosticResult(
            tests=pd.DataFrame(
                [
                    _safe_test(
                        "Diagnostics des résidus",
                        np.nan,
                        None,
                        "Non calculables sans degré de liberté résiduel",
                    )
                ]
            ),
            influence=influence_table,
            vif=vif,
            messages=list(dict.fromkeys(messages)),
            thresholds={},
            available=False,
            status="Modèle saturé",
        )

    finite_residuals = residuals[np.isfinite(residuals)]
    # Une simulation n'a pas de hasard : ces tests n'y ont pas de sens.
    tested = not result.config.deterministic
    if tested and 3 <= len(finite_residuals) <= 5000 and np.std(finite_residuals) > 1e-14:
        shapiro = stats.shapiro(finite_residuals)
        rows.append(
            _safe_test(
                "Shapiro-Wilk (normalité)",
                float(shapiro.statistic),
                float(shapiro.pvalue),
                "Normalité non remise en cause" if shapiro.pvalue > alpha else "Écart à la normalité détecté",
            )
        )
        if shapiro.pvalue <= alpha:
            messages.append(
                "Les résidus s'écartent de la normalité. Vérifiez les valeurs aberrantes, la transformation de la réponse et les termes manquants."
            )

    if tested and np.std(finite_residuals) > 1e-14:
        jb_stat, jb_p, _, _ = jarque_bera(finite_residuals)
        rows.append(
            _safe_test(
                "Jarque-Bera (normalité)",
                float(jb_stat),
                float(jb_p),
                "Normalité non remise en cause" if jb_p > alpha else "Écart à la normalité détecté",
            )
        )

    checks = _small_sample_checks(residuals, exog, np.asarray(model.fittedvalues, dtype=float))
    if tested and checks is not None:
        spread, spread_p, dw, dw_p = checks
        if np.isfinite(spread):
            rows.append(
                _safe_test(
                    "Breusch-Pagan (variance constante)",
                    spread,
                    spread_p,
                    "Variance constante plausible" if spread_p > alpha else "Hétéroscédasticité probable",
                )
            )
            if spread_p <= alpha:
                messages.append(
                    "La variance des résidus semble non constante. Examinez une transformation, une pondération ou une variable explicative manquante."
                )
        if result.split_plot is None:
            rows.append(
                _safe_test(
                    "Durbin-Watson (indépendance)",
                    dw,
                    dw_p,
                    "Pas d'alerte" if dw_p > alpha else "Autocorrélation ou dérive possible",
                )
            )
            if dw_p <= alpha:
                messages.append(
                    "Les résidus pourraient dépendre de l'ordre d'essai. Vérifiez la randomisation, la dérive thermique, le lot matière et la stabilisation."
                )

    # Mêmes repères que Minitab : ils signalent peu de points dans un petit plan.
    residual_limit = 2.0
    leverage_limit = min(3.0 * p / n, 0.99)
    cooks_limit = 4.0 / max(n, 1)
    dffits_limit = 2.0 * np.sqrt(p / max(n, 1))

    try:
        influence = model.get_influence()
        standardized = np.asarray(influence.resid_studentized_internal, dtype=float)
        studentized = np.asarray(influence.resid_studentized_external, dtype=float)
        leverage = np.asarray(influence.hat_matrix_diag, dtype=float)
        cooks = np.asarray(influence.cooks_distance[0], dtype=float)
        dffits = np.asarray(influence.dffits[0], dtype=float)
    except Exception as exc:
        messages.append(f"Les diagnostics d'influence n'ont pas pu être calculés : {exc}")
        standardized = np.full(n, np.nan)
        studentized = np.full(n, np.nan)
        leverage = np.full(n, np.nan)
        cooks = np.full(n, np.nan)
        dffits = np.full(n, np.nan)

    # Un essai que le modèle suit forcément n'a pas de résidu : 0 divisé par 0 ne veut rien dire.
    standardized[leverage > 1 - 1e-8] = np.nan
    # Un modèle exact, fréquent en simulation, ne laisse que des arrondis de calcul.
    if np.max(np.abs(residuals)) <= 1e-9 * np.ptp(np.asarray(model.model.endog, dtype=float)):
        for column in (standardized, studentized, cooks, dffits):
            column[:] = np.nan

    influence_table = pd.DataFrame(
        {
            "Observation": np.arange(1, n + 1),
            "Valeur_observee": np.asarray(model.model.endog, dtype=float),
            "Valeur_ajustee": fitted,
            "Residu": residuals,
            "Residu_standardise": standardized,
            "Residu_studentise": studentized,
            "Levier": leverage,
            "Cook_D": cooks,
            "DFFITS": dffits,
        }
    )
    influence_table["Alerte_residu"] = np.abs(standardized) > residual_limit
    influence_table["Alerte_levier"] = leverage > leverage_limit
    influence_table["Alerte_Cook"] = cooks > cooks_limit
    influence_table["Alerte_DFFITS"] = np.abs(dffits) > dffits_limit
    influence_table["Alerte_globale"] = influence_table[
        ["Alerte_residu", "Alerte_levier"]
    ].any(axis=1)

    count_flagged = int(influence_table["Alerte_globale"].sum())
    if count_flagged:
        messages.append(
            "Un essai pèse beaucoup sur le modèle ou s'écarte des autres. Ne le supprimez pas d'office : "
            "cherchez d'abord une erreur de mesure ou une cause particulière."
            if count_flagged == 1
            else f"{count_flagged} essais pèsent beaucoup sur le modèle ou s'écartent des autres. Ne les supprimez "
            "pas d'office : cherchez d'abord une erreur de mesure ou une cause particulière."
        )

    if result.fit_statistics.get("Condition_number", 0) > 1000:
        messages.append(
            "Le nombre de condition de la matrice est élevé. Centrez/codifiez les facteurs et vérifiez les termes redondants."
        )

    predicted = result.fit_statistics["R2_predit"]
    prediction_bad = bool(np.isfinite(predicted) and predicted < 0)
    if prediction_bad:
        messages.append(
            "Le R² prédit est négatif : ce modèle prévoit moins bien de nouveaux essais que la simple moyenne. "
            "N'utilisez pas ses prévisions pour choisir un réglage."
        )
    elif np.isfinite(predicted) and result.fit_statistics["R2_ajuste"] - predicted > 0.2:
        messages.append(
            "Le R² prédit est nettement plus faible que le R² ajusté : le modèle contient peut-être trop de termes. "
            "Confirmez ses prévisions par de nouveaux essais."
        )

    lack_of_fit = result.lack_of_fit
    lof_row = lack_of_fit[lack_of_fit["Source"] == "Manque d'ajustement"]
    lack_of_fit_bad = False
    if not lof_row.empty and pd.notna(lof_row.iloc[0]["p"]):
        p_value = float(lof_row.iloc[0]["p"])
        if p_value <= alpha:
            lack_of_fit_bad = True
            messages.append(
                "Le manque d'ajustement est significatif : le modèle actuel ne décrit pas suffisamment la réponse. Ajoutez une courbure, une interaction ou réduisez le domaine."
            )
        else:
            messages.append("Aucun manque d'ajustement significatif n'est détecté avec les répétitions disponibles.")

    curvature_bad = bool(result.curvature.get("available") and result.curvature.get("p", 1.0) <= alpha)
    if curvature_bad:
        messages.append(
            "Une courbure est détectée entre les sommets et le centre. Utilisez un modèle quadratique et un plan de surface de réponse."
        )

    if lack_of_fit_bad or curvature_bad or prediction_bad:
        status = "Modèle à améliorer"
    elif count_flagged or any("semble" in message or "pourraient" in message or "peut-être" in message for message in messages):
        status = "Précautions nécessaires"
    else:
        status = "Modèle acceptable"

    return DiagnosticResult(
        tests=pd.DataFrame(rows, columns=["Test", "Statistique", "p", "Conclusion"]),
        influence=influence_table,
        vif=vif,
        messages=list(dict.fromkeys(messages)),
        thresholds={
            "residu_standardise": residual_limit,
            "levier": leverage_limit,
            "Cook_D": cooks_limit,
            "DFFITS": dffits_limit,
        },
        available=True,
        status=status,
    )

