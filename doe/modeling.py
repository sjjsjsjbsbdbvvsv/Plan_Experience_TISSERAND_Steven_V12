from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from patsy import build_design_matrices
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm


@dataclass(slots=True)
class AnalysisConfig:
    include_interactions: bool = True
    include_quadratic: bool = False
    alpha: float = 0.05
    anova_type: int = 2
    block_column: str | None = None


@dataclass
class DOEModelResult:
    model: Any
    formula: str
    response: str
    factors: list[str]
    quantitative_factors: list[str]
    categorical_factors: list[str]
    original_to_internal: dict[str, str]
    internal_to_original: dict[str, str]
    clean_original: pd.DataFrame
    clean_internal: pd.DataFrame
    anova: pd.DataFrame
    coefficients: pd.DataFrame
    fit_statistics: dict[str, float]
    lack_of_fit: pd.DataFrame
    curvature: dict[str, Any]
    model_units: str = "physical"
    factor_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def _to_internal_prediction_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = [factor for factor in self.factors if factor not in frame.columns]
        if missing:
            raise ValueError(f"Facteurs manquants pour la prédiction : {', '.join(missing)}")
        internal = pd.DataFrame(index=frame.index)
        for original, internal_name in self.original_to_internal.items():
            if original in frame.columns:
                internal[internal_name] = frame[original]
        return internal

    def _prediction_summary(self, internal: pd.DataFrame, alpha: float) -> pd.DataFrame:
        """Prévision du modèle, moyennée sur les blocs lorsqu'il en contient.

        Un futur réglage n'appartient à aucun des blocs de l'étude : la prévision porte
        donc sur un bloc moyen.
        """
        if "BlockFactor" not in self.clean_internal.columns or "BlockFactor" in internal.columns:
            return self.model.get_prediction(internal).summary_frame(alpha=alpha)
        design_info = self.model.model.data.design_info
        levels = pd.unique(self.clean_internal["BlockFactor"])
        matrices = [
            np.asarray(build_design_matrices([design_info], internal.assign(BlockFactor=level))[0])
            for level in levels
        ]
        average = np.mean(matrices, axis=0)
        return self.model.get_prediction(average, transform=False).summary_frame(alpha=alpha)

    def predict(self, frame: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
        """Prédit avec des facteurs exprimés dans les unités du modèle."""
        internal = self._to_internal_prediction_frame(frame)
        prediction = self._prediction_summary(internal, alpha)
        output = frame.copy().reset_index(drop=True)
        prediction = prediction.reset_index(drop=True)
        return pd.concat([output, prediction], axis=1)

    def physical_to_model(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Convertit des réglages physiques vers les unités utilisées pour l'ajustement."""
        converted = frame.copy()
        if self.model_units != "coded":
            return converted
        for factor in self.quantitative_factors:
            metadata = self.factor_metadata.get(factor, {})
            if not metadata:
                continue
            low = float(metadata.get("low"))
            high = float(metadata.get("high"))
            center = (low + high) / 2.0
            half_range = (high - low) / 2.0
            if abs(half_range) <= 1e-12:
                converted[factor] = 0.0
            else:
                converted[factor] = (pd.to_numeric(converted[factor]) - center) / half_range
        return converted

    def model_to_physical(self, frame: pd.DataFrame) -> pd.DataFrame:
        converted = frame.copy()
        if self.model_units != "coded":
            return converted
        for factor in self.quantitative_factors:
            metadata = self.factor_metadata.get(factor, {})
            if not metadata:
                continue
            low = float(metadata.get("low"))
            high = float(metadata.get("high"))
            center = (low + high) / 2.0
            converted[factor] = center + pd.to_numeric(converted[factor]) * ((high - low) / 2.0)
        return converted

    def physical_domain(self, factor: str) -> tuple[Any, Any]:
        metadata = self.factor_metadata.get(factor, {})
        if metadata:
            if factor in self.categorical_factors:
                levels = list(metadata.get("levels") or [])
                if levels:
                    return levels[0], levels[-1]
            return metadata.get("low"), metadata.get("high")
        series = self.clean_original[factor]
        if factor in self.categorical_factors:
            levels = series.dropna().unique().tolist()
            return levels[0], levels[-1]
        return float(series.min()), float(series.max())

    def predict_physical(self, frame: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
        """Prédit à partir de réglages saisis dans les unités atelier."""
        model_frame = self.physical_to_model(frame)
        internal = self._to_internal_prediction_frame(model_frame)
        prediction = self._prediction_summary(internal, alpha)
        output = frame.copy().reset_index(drop=True)
        return pd.concat([output, prediction.reset_index(drop=True)], axis=1)


def _safe_internal_names(columns: list[str], prefix: str) -> dict[str, str]:
    return {column: f"{prefix}{index + 1}" for index, column in enumerate(columns)}


def _build_formula(
    response_internal: str,
    factor_map: dict[str, str],
    quantitative: set[str],
    categorical: set[str],
    config: AnalysisConfig,
    block_internal: str | None,
) -> str:
    def term(original: str) -> str:
        internal = factor_map[original]
        return f"C({internal})" if original in categorical else internal

    main_terms = [term(name) for name in factor_map]
    terms = list(main_terms)

    if config.include_interactions:
        for first, second in combinations(factor_map, 2):
            terms.append(f"{term(first)}:{term(second)}")

    if config.include_quadratic:
        for name in factor_map:
            if name in quantitative:
                terms.append(f"I({factor_map[name]} ** 2)")

    if block_internal is not None:
        terms.append(f"C({block_internal})")

    if not terms:
        return f"{response_internal} ~ 1"
    return f"{response_internal} ~ " + " + ".join(terms)


def _press_r_squared(model: Any, y: np.ndarray) -> tuple[float, float]:
    """Calcule le R² prédit par PRESS uniquement lorsqu'il est estimable.

    Un modèle saturé a des leviers égaux à 1 et reproduit artificiellement les
    observations. Dans ce cas, afficher un R² prédit serait trompeur.
    """
    if float(model.df_resid) <= 0:
        return np.nan, np.nan
    influence = model.get_influence()
    leverage = np.asarray(influence.hat_matrix_diag, dtype=float)
    residuals = np.asarray(model.resid, dtype=float)
    denominator = 1.0 - leverage
    if np.any(np.abs(denominator) < 1e-10):
        return np.nan, np.nan
    press = float(np.sum((residuals / denominator) ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    predicted_r2 = np.nan if sst <= 1e-12 else 1.0 - press / sst
    return predicted_r2, press


def _coefficient_table(model: Any, alpha: float) -> pd.DataFrame:
    valid_tests = float(model.df_resid) > 0
    if valid_tests:
        confidence = model.conf_int(alpha=alpha)
        errors = np.asarray(model.bse, dtype=float)
        t_values = np.asarray(model.tvalues, dtype=float)
        p_values = np.asarray(model.pvalues, dtype=float)
        low_values = confidence.iloc[:, 0].to_numpy(dtype=float)
        high_values = confidence.iloc[:, 1].to_numpy(dtype=float)
    else:
        size = len(model.params)
        errors = np.full(size, np.nan)
        t_values = np.full(size, np.nan)
        p_values = np.full(size, np.nan)
        low_values = np.full(size, np.nan)
        high_values = np.full(size, np.nan)

    table = pd.DataFrame(
        {
            "Terme": model.params.index,
            "Coefficient": model.params.values,
            "Erreur_type": errors,
            "t": t_values,
            "p": p_values,
            f"IC_{int((1-alpha)*100)}_bas": low_values,
            f"IC_{int((1-alpha)*100)}_haut": high_values,
        }
    )
    table["Effet_2xCoef"] = np.where(
        table["Terme"].eq("Intercept"), np.nan, 2.0 * table["Coefficient"]
    )
    table["Effet_standardise"] = table["t"]
    table["Significatif"] = (table["p"] <= alpha) if valid_tests else False
    table["Tests_valides"] = valid_tests
    return table


def _anova_table(model: Any, requested_type: int) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    if float(model.df_resid) <= 0:
        warnings.append(
            "ANOVA de significativité indisponible : le modèle ne possède aucun degré de liberté résiduel."
        )
        return pd.DataFrame(
            columns=["Source", "Somme_carres", "DDL", "Carre_moyen", "F", "p"]
        ), warnings
    try:
        table = anova_lm(model, typ=requested_type)
    except Exception as exc:
        warnings.append(
            f"ANOVA de type {requested_type} impossible ({exc}). Une ANOVA séquentielle de type I a été utilisée."
        )
        try:
            table = anova_lm(model, typ=1)
        except Exception as fallback_exc:
            warnings.append(f"ANOVA indisponible : {fallback_exc}")
            return pd.DataFrame(
                columns=["Source", "Somme_carres", "DDL", "Carre_moyen", "F", "p"]
            ), warnings
    table = table.reset_index().rename(
        columns={
            "index": "Source",
            "sum_sq": "Somme_carres",
            "df": "DDL",
            "mean_sq": "Carre_moyen",
            "F": "F",
            "PR(>F)": "p",
        }
    )
    return table, warnings


def _lack_of_fit_table(
    model: Any,
    data: pd.DataFrame,
    factor_internal: list[str],
    response_internal: str,
) -> pd.DataFrame:
    grouped = data.groupby(factor_internal, dropna=False)[response_internal]
    pure_error_ss = 0.0
    pure_error_df = 0
    for _, values in grouped:
        array = values.to_numpy(dtype=float)
        if len(array) > 1:
            pure_error_ss += float(np.sum((array - np.mean(array)) ** 2))
            pure_error_df += len(array) - 1

    residual_ss = float(np.sum(np.asarray(model.resid, dtype=float) ** 2))
    residual_df = int(round(float(model.df_resid)))
    lack_of_fit_ss = max(0.0, residual_ss - pure_error_ss)
    lack_of_fit_df = residual_df - pure_error_df

    rows = [
        {
            "Source": "Erreur résiduelle",
            "Somme_carres": residual_ss,
            "DDL": residual_df,
            "Carre_moyen": residual_ss / residual_df if residual_df > 0 else np.nan,
            "F": np.nan,
            "p": np.nan,
        }
    ]

    if pure_error_df > 0:
        pure_ms = pure_error_ss / pure_error_df
        rows.append(
            {
                "Source": "Erreur pure",
                "Somme_carres": pure_error_ss,
                "DDL": pure_error_df,
                "Carre_moyen": pure_ms,
                "F": np.nan,
                "p": np.nan,
            }
        )
        if lack_of_fit_df > 0:
            lof_ms = lack_of_fit_ss / lack_of_fit_df
            f_value = lof_ms / pure_ms if pure_ms > 0 else np.inf
            p_value = float(stats.f.sf(f_value, lack_of_fit_df, pure_error_df))
            rows.append(
                {
                    "Source": "Manque d'ajustement",
                    "Somme_carres": lack_of_fit_ss,
                    "DDL": lack_of_fit_df,
                    "Carre_moyen": lof_ms,
                    "F": f_value,
                    "p": p_value,
                }
            )
    return pd.DataFrame(rows)


def _curvature_test(
    data: pd.DataFrame,
    quantitative_internal: list[str],
    response_internal: str,
) -> dict[str, Any]:
    if not quantitative_internal:
        return {"available": False, "reason": "Aucun facteur quantitatif."}

    matrix = data[quantitative_internal].to_numpy(dtype=float)
    center_mask = np.all(np.isclose(matrix, 0.0, atol=1e-9), axis=1)
    # Dans un CCD rotatable inscrit, les sommets sont à la même distance du centre, sous 1.
    magnitude = np.abs(matrix)
    corner_mask = np.all(np.isclose(magnitude, magnitude[:, :1], atol=1e-6), axis=1) & (
        magnitude[:, 0] > 0.1
    )
    center_values = data.loc[center_mask, response_internal].to_numpy(dtype=float)
    corner_values = data.loc[corner_mask, response_internal].to_numpy(dtype=float)

    if len(center_values) < 2 or len(corner_values) < 2:
        return {
            "available": False,
            "reason": "Il faut au moins deux points centraux et deux points de sommets.",
            "n_center": len(center_values),
            "n_corner": len(corner_values),
        }

    test = stats.ttest_ind(center_values, corner_values, equal_var=False, nan_policy="omit")
    return {
        "available": True,
        "n_center": len(center_values),
        "n_corner": len(corner_values),
        "mean_center": float(np.mean(center_values)),
        "mean_corner": float(np.mean(corner_values)),
        "difference": float(np.mean(center_values) - np.mean(corner_values)),
        "t": float(test.statistic),
        "p": float(test.pvalue),
    }


def fit_doe_model(
    data: pd.DataFrame,
    *,
    response: str,
    factors: list[str],
    categorical_factors: list[str] | None = None,
    config: AnalysisConfig | None = None,
    model_units: str = "physical",
    factor_metadata: dict[str, dict[str, Any]] | None = None,
) -> DOEModelResult:
    config = config or AnalysisConfig()
    categorical_factors = categorical_factors or []
    factor_metadata = factor_metadata or {}
    if model_units not in {"physical", "coded"}:
        raise ValueError("model_units doit valoir 'physical' ou 'coded'.")
    categorical_set = set(categorical_factors)
    quantitative_set = set(factors) - categorical_set

    required = [response, *factors]
    if config.block_column:
        required.append(config.block_column)
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {', '.join(missing)}")

    clean_original = data[required].copy()
    clean_original[response] = pd.to_numeric(clean_original[response], errors="coerce")
    for factor in quantitative_set:
        clean_original[factor] = pd.to_numeric(clean_original[factor], errors="coerce")
    clean_original = clean_original.dropna(subset=[response, *factors]).reset_index(drop=True)
    if len(clean_original) < 4:
        raise ValueError("Au moins quatre observations complètes sont nécessaires.")

    factor_map = _safe_internal_names(factors, "X")
    response_internal = "Y"
    original_to_internal = dict(factor_map)
    original_to_internal[response] = response_internal
    block_internal = None
    if config.block_column:
        block_internal = "BlockFactor"
        original_to_internal[config.block_column] = block_internal

    clean_internal = clean_original.rename(columns=original_to_internal)
    internal_to_original = {value: key for key, value in original_to_internal.items()}
    formula = _build_formula(
        response_internal,
        factor_map,
        quantitative_set,
        categorical_set,
        config,
        block_internal,
    )

    model = ols(formula, data=clean_internal).fit()
    warnings: list[str] = []
    if model.df_resid <= 0:
        warnings.append(
            "Le modèle est saturé ou sur-paramétré : aucun degré de liberté résiduel. "
            "Les coefficients peuvent être calculés, mais les valeurs p, intervalles, diagnostics et R² prédit sont masqués. "
            "Ajoutez des répétitions ou réduisez le nombre de termes."
        )
    design_matrix = np.asarray(model.model.exog, dtype=float)
    rank = int(np.linalg.matrix_rank(design_matrix))
    if rank < design_matrix.shape[1]:
        warnings.append(
            "La matrice du modèle est de rang réduit : certains termes sont aliasés ou non estimables."
        )

    anova, anova_warnings = _anova_table(model, config.anova_type)
    warnings.extend(anova_warnings)
    coefficients = _coefficient_table(model, config.alpha)

    # Remplace les identifiants techniques X1, X2... par les noms métier dans les tableaux.
    display_map = {factor_map[name]: name for name in factors}
    if block_internal is not None and config.block_column:
        display_map[block_internal] = config.block_column

    def display_term(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        output = value
        for internal_name, original_name in sorted(display_map.items(), key=lambda item: -len(item[0])):
            output = output.replace(internal_name, original_name)
        return output

    coefficients["Terme"] = coefficients["Terme"].map(display_term)
    if "Source" in anova.columns:
        anova["Source"] = anova["Source"].map(display_term)

    predicted_r2, press = _press_r_squared(model, clean_internal[response_internal].to_numpy())
    rmse = float(np.sqrt(model.mse_resid)) if model.df_resid > 0 else np.nan
    fit_statistics = {
        "N": float(model.nobs),
        "R2": float(model.rsquared),
        "R2_ajuste": float(model.rsquared_adj) if model.df_resid > 0 else np.nan,
        "R2_predit": float(predicted_r2),
        "PRESS": float(press),
        "RMSE": rmse,
        "AIC": float(model.aic),
        "BIC": float(model.bic),
        "DDL_residuels": float(model.df_resid),
        "Rang_X": float(rank),
        "Colonnes_X": float(design_matrix.shape[1]),
        "Condition_number": float(np.linalg.cond(design_matrix)),
        "Tests_valides": float(model.df_resid > 0),
        "Modele_sature": float(model.df_resid <= 0),
    }

    factor_internal = [factor_map[name] for name in factors]
    quantitative_internal = [factor_map[name] for name in factors if name in quantitative_set]
    # Deux essais identiques placés dans des blocs différents ne sont pas de l'erreur pure.
    replicate_columns = factor_internal + ([block_internal] if block_internal else [])
    lack_of_fit = _lack_of_fit_table(model, clean_internal, replicate_columns, response_internal)
    curvature = _curvature_test(clean_internal, quantitative_internal, response_internal)

    return DOEModelResult(
        model=model,
        formula=formula,
        response=response,
        factors=factors,
        quantitative_factors=[name for name in factors if name in quantitative_set],
        categorical_factors=[name for name in factors if name in categorical_set],
        original_to_internal=original_to_internal,
        internal_to_original=internal_to_original,
        clean_original=clean_original,
        clean_internal=clean_internal,
        anova=anova,
        coefficients=coefficients,
        fit_statistics=fit_statistics,
        lack_of_fit=lack_of_fit,
        curvature=curvature,
        model_units=model_units,
        factor_metadata=factor_metadata,
        warnings=warnings,
    )
