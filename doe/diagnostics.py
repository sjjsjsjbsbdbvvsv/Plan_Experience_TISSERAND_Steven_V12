from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera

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
    if 3 <= len(finite_residuals) <= 5000 and np.std(finite_residuals) > 1e-14:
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

    if np.std(finite_residuals) > 1e-14:
        jb_stat, jb_p, _, _ = jarque_bera(finite_residuals)
        rows.append(
            _safe_test(
                "Jarque-Bera (normalité)",
                float(jb_stat),
                float(jb_p),
                "Normalité non remise en cause" if jb_p > alpha else "Écart à la normalité détecté",
            )
        )

    try:
        bp_stat, bp_p, _, _ = het_breuschpagan(residuals, exog)
        if np.isfinite(bp_stat) and np.isfinite(bp_p):
            rows.append(
                _safe_test(
                    "Breusch-Pagan (variance constante)",
                    float(bp_stat),
                    float(bp_p),
                    "Variance constante plausible" if bp_p > alpha else "Hétéroscédasticité probable",
                )
            )
            if bp_p <= alpha:
                messages.append(
                    "La variance des résidus semble non constante. Examinez une transformation, une pondération ou une variable explicative manquante."
                )
    except Exception as exc:
        messages.append(f"Le test de variance constante n'a pas pu être calculé : {exc}")

    dw = float(durbin_watson(residuals))
    if np.isfinite(dw) and result.split_plot is None:
        rows.append(
            _safe_test(
                "Durbin-Watson (indépendance)",
                dw,
                None,
                "Pas d'alerte forte" if 1.5 <= dw <= 2.5 else "Autocorrélation ou dérive possible",
            )
        )
        if not 1.5 <= dw <= 2.5:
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
            f"{count_flagged} observation(s) sont influentes ou atypiques. Ne les supprimez pas automatiquement : recherchez une erreur de mesure ou une cause spéciale."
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
        tests=pd.DataFrame(rows),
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

