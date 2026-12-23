from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from itertools import combinations, product
from typing import Any

import numpy as np
import pandas as pd
from patsy import build_design_matrices, dmatrix
from scipy import stats
from statsmodels.regression.linear_model import OLS, RegressionResults

from .lenth import LenthResult, lenth_analysis
from .mixed import MixedFit, fit_mixed

Term = tuple[str, ...]

_BLOCK = "BlockFactor"
_CURVATURE = "PointCentral"
CURVATURE_LABEL = "Courbure (points centraux)"
_LINEAR_TRANSFORMS = {None, 1}


@dataclass(slots=True)
class AnalysisConfig:
    """Réglages de l'analyse.

    ``terms`` fixe les termes un par un : ``("A",)``, ``("A", "B")`` pour une interaction,
    ``("A", "A")`` pour un carré. Sans ``terms``, les options ``include_*`` s'appliquent.
    ``transform`` : ``"log"`` ou une puissance de Box-Cox (0.5, -1...).
    ``curvature`` : ``"auto"`` isole les points centraux d'un plan à deux niveaux.
    ``deterministic`` : résultats d'une simulation, sans erreur de mesure donc sans valeurs p.
    ``hard_factors`` : facteurs difficiles à changer, réglés une fois par ``whole_plot_column``.
    """

    include_interactions: bool = True
    include_quadratic: bool = False
    alpha: float = 0.05
    block_column: str | None = None
    terms: list[Term] | None = None
    covariates: list[str] = field(default_factory=list)
    transform: str | float | None = None
    curvature: bool | str = "auto"
    mixture_factors: list[str] = field(default_factory=list)
    hard_factors: list[str] = field(default_factory=list)
    whole_plot_column: str | None = None
    deterministic: bool = False


@dataclass(slots=True)
class SplitPlotErrors:
    """Les deux erreurs d'un plan à parcelles divisées.

    ``mixed`` est rempli quand le plan n'est pas équilibré : chaque test mélange alors les
    deux erreurs, avec ses propres degrés de liberté.
    """

    whole_ms: float
    whole_df: int
    sub_ms: float
    sub_df: int
    plot_size: float
    mixed: MixedFit | None = None

    @property
    def run_variance(self) -> float:
        return self.mixed.run_variance if self.mixed is not None else self.sub_ms

    @property
    def plot_variance(self) -> float:
        """Variance ajoutée par chaque nouveau réglage des facteurs difficiles."""
        if self.mixed is not None:
            return self.mixed.plot_variance
        if not np.isfinite(self.whole_ms):
            return np.nan
        return max(0.0, (self.whole_ms - self.sub_ms) / self.plot_size)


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
    terms: list[Term] = field(default_factory=list)
    dropped_terms: list[str] = field(default_factory=list)
    transform: str | float | None = None
    lenth: LenthResult | None = None
    split_plot: SplitPlotErrors | None = None
    config: AnalysisConfig = field(default_factory=AnalysisConfig)
    design_info: Any = None
    covariance_sub: np.ndarray | None = None
    covariance_whole: np.ndarray | None = None
    error_model: Any = None

    def _to_internal_prediction_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = [factor for factor in self.factors if factor not in frame.columns]
        if missing:
            raise ValueError(f"Facteurs manquants pour la prédiction : {', '.join(missing)}")
        internal = pd.DataFrame(index=frame.index)
        for original, internal_name in self.original_to_internal.items():
            if original in frame.columns:
                internal[internal_name] = frame[original]
        for covariate in self.config.covariates:
            name = self.original_to_internal[covariate]
            if name not in internal:
                internal[name] = self.clean_internal[name].mean()
        return internal

    def _model_matrix(self, internal: pd.DataFrame) -> np.ndarray:
        """Matrice du modèle pour de futurs essais : bloc moyen, hors point central."""
        internal = internal.copy()
        for name in (_BLOCK, _CURVATURE):
            if name in self.clean_internal.columns:
                internal[name] = self.clean_internal[name].iloc[0]
        matrix = np.array(
            build_design_matrices([self.design_info], internal, NA_action="raise")[0], dtype=float
        )
        for index, name in enumerate(self.design_info.column_names):
            if _BLOCK in name or _CURVATURE in name:
                # Codés à somme nulle, les blocs valent zéro pour un bloc moyen.
                matrix[:, index] = 0.0
        return matrix

    @property
    def has_curved_scale(self) -> bool:
        """Vrai si la réponse a été transformée : un écart n'a alors plus d'intervalle simple."""
        return self.transform not in _LINEAR_TRANSFORMS

    def physical_matrix(self, frame: pd.DataFrame) -> np.ndarray:
        """Lignes de la matrice du modèle pour des réglages en unités atelier."""
        return self._model_matrix(self._to_internal_prediction_frame(self.physical_to_model(frame)))

    def mean_variance(self, exog: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Variance de ``exog·coefficients`` et ses degrés de liberté. NaN si l'erreur est inconnue."""
        missing = np.full(len(exog), np.nan)
        if self.split_plot is None:
            if float(self.model.df_resid) <= 0 or self.config.deterministic:
                return missing, missing
            variance = np.einsum("ij,jk,ik->i", exog, self.covariance_sub, exog)
            return variance * float(self.model.mse_resid), np.full(len(exog), float(self.model.df_resid))
        errors = self.split_plot
        if errors.mixed is not None:
            return errors.mixed.variance(exog)
        if errors.whole_df <= 0 or errors.sub_df <= 0:
            return missing, missing
        sub = np.einsum("ij,jk,ik->i", exog, self.covariance_sub, exog) * errors.sub_ms
        whole = np.einsum("ij,jk,ik->i", exog, self.covariance_whole, exog) * errors.whole_ms
        return sub + whole, _satterthwaite(sub, errors.sub_df, whole, errors.whole_df)

    def beyond_runs(self, frame: pd.DataFrame) -> np.ndarray:
        """Réglages plus loin du centre que tous les essais : des coins que le plan n'a pas visités."""
        names = self.quantitative_factors
        if self.model_units != "coded" or not names:
            return np.zeros(len(frame), dtype=bool)
        # Les essais ajustés sont déjà codés, contrairement aux réglages demandés.
        done = self.clean_original[names].to_numpy(dtype=float)
        asked = self.physical_to_model(frame[self.factors])[names].to_numpy(dtype=float)
        return np.sum(asked**2, axis=1) > 1.02 * np.max(np.sum(done**2, axis=1))

    def always_positive(self) -> bool:
        """Toutes les mesures sont positives : une masse, une contrainte ou une durée, le plus souvent."""
        return bool(self.clean_original[self.response].min() > 0)

    def predicts_below_zero(self) -> bool:
        """Le modèle annonce une valeur nulle ou négative là où il a des essais, sans qu'aucune mesure le soit."""
        if self.model_units != "coded" or self.config.mixture_factors or not self.always_positive():
            return False
        numbers = self.quantitative_factors
        levels = [
            (-1.0, -0.5, 0.0, 0.5, 1.0) if name in numbers else tuple(self.clean_original[name].unique())
            for name in self.factors
        ]
        if np.prod([float(len(choices)) for choices in levels]) <= 5000:
            grid = pd.DataFrame(list(product(*levels)), columns=self.factors)
        else:
            rng = np.random.default_rng(0)
            grid = pd.DataFrame(
                {name: rng.choice(choices, 5000) for name, choices in zip(self.factors, levels, strict=True)}
            )
        if numbers:
            # Au-delà des essais, une valeur négative ne dit rien du modèle là où il sert.
            reach = np.sum(self.clean_original[numbers].to_numpy(dtype=float) ** 2, axis=1).max()
            grid = grid[np.sum(grid[numbers].to_numpy(dtype=float) ** 2, axis=1) <= 1.02 * reach]
        return bool((self.predict(grid)["mean"] <= 0).any())

    def likely_range(self, mean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Où le vrai calcul devrait tomber, d'après l'erreur du modèle sur les calculs qu'on lui cache.

        Réservé aux simulations, qui n'ont pas de hasard donc pas d'intervalle. NaN si l'erreur est inconnue.
        """
        mean = np.asarray(mean, dtype=float)
        error = self.fit_statistics["Erreur_modele"]
        if not self.config.deterministic or not np.isfinite(error):
            return np.full(len(mean), np.nan), np.full(len(mean), np.nan)
        # Un modèle exact garde une petite marge : les résultats saisis sont arrondis.
        spread = float(np.ptp(np.asarray(self.model.model.endog, dtype=float)))
        margin = 2 * max(error, 0.0025 * spread)
        center = apply_transform(mean, self.transform)
        return tuple(inverse_transform(center + sign * margin, self.transform) for sign in (-1, 1))

    def _prediction_summary(
        self, internal: pd.DataFrame, alpha: float, future_n: int = 1
    ) -> pd.DataFrame:
        exog = self._model_matrix(internal)
        mean = exog @ np.asarray(self.model.params, dtype=float)
        missing = np.full(len(mean), np.nan)
        mean_variance = observation_variance = degrees = observation_degrees = missing
        if self.split_plot is None:
            if float(self.model.df_resid) > 0 and not self.config.deterministic:
                scale = float(self.model.mse_resid)
                mean_variance = np.einsum("ij,jk,ik->i", exog, self.covariance_sub, exog) * scale
                observation_variance = mean_variance + scale / future_n
                degrees = observation_degrees = np.full(len(mean), float(self.model.df_resid))
        elif self.split_plot.mixed is not None:
            mixed = self.split_plot.mixed
            mean_variance, degrees = mixed.variance(exog)
            # Un futur essai a sa propre parcelle : ses deux erreurs s'ajoutent.
            observation_variance, observation_degrees = mixed.variance(exog, (1.0, 1.0 / future_n))
        elif self.split_plot.whole_df > 0 and self.split_plot.sub_df > 0:
            errors = self.split_plot
            sub = np.einsum("ij,jk,ik->i", exog, self.covariance_sub, exog) * errors.sub_ms
            whole = np.einsum("ij,jk,ik->i", exog, self.covariance_whole, exog) * errors.whole_ms
            mean_variance = sub + whole
            degrees = _satterthwaite(sub, errors.sub_df, whole, errors.whole_df)
            # Un futur essai a sa propre parcelle : ses deux erreurs s'ajoutent.
            size = errors.plot_size
            if errors.plot_variance > 0:
                sub = sub + errors.sub_ms * (1.0 / future_n - 1.0 / size)
                whole = whole + errors.whole_ms / size
            else:
                sub = sub + errors.sub_ms / future_n
            observation_variance = sub + whole
            observation_degrees = _satterthwaite(sub, errors.sub_df, whole, errors.whole_df)
        mean_error = np.sqrt(mean_variance)
        mean_margin = stats.t.ppf(1 - alpha / 2, degrees) * mean_error
        margin = stats.t.ppf(1 - alpha / 2, observation_degrees) * np.sqrt(observation_variance)
        table = pd.DataFrame(
            {
                "mean": mean,
                "mean_se": mean_error,
                "mean_ci_lower": mean - mean_margin,
                "mean_ci_upper": mean + mean_margin,
                "obs_ci_lower": mean - margin,
                "obs_ci_upper": mean + margin,
            }
        )
        if self.transform in _LINEAR_TRANSFORMS:
            return table
        bounds = {
            name: inverse_transform(table[name].to_numpy(), self.transform)
            for name in table
            if name != "mean_se"
        }
        for low, high in (("mean_ci_lower", "mean_ci_upper"), ("obs_ci_lower", "obs_ci_upper")):
            pair = np.vstack([bounds[low], bounds[high]])
            # Une puissance négative inverse l'ordre des bornes.
            bounds[low], bounds[high] = pair.min(axis=0), pair.max(axis=0)
            unknown = np.isnan(pair).any(axis=0)
            bounds[low][unknown] = bounds[high][unknown] = np.nan
        return pd.DataFrame({**bounds, "mean_se": np.nan})[list(table.columns)]

    def predict(self, frame: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
        """Prédit avec des facteurs exprimés dans les unités du modèle."""
        prediction = self._prediction_summary(self._to_internal_prediction_frame(frame), alpha)
        return pd.concat([frame.reset_index(drop=True), prediction], axis=1)

    def _coded_factors(self) -> list[tuple[str, float, float]]:
        """Facteurs codés, avec le milieu et la demi-étendue de leur plage."""
        coded = []
        if self.model_units != "coded":
            return coded
        for factor in self.quantitative_factors:
            metadata = self.factor_metadata.get(factor, {})
            if not metadata or factor in self.config.mixture_factors:
                continue
            low, high = float(metadata["low"]), float(metadata["high"])
            coded.append((factor, (low + high) / 2.0, (high - low) / 2.0))
        return coded

    def physical_to_model(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Convertit des réglages physiques vers les unités utilisées pour l'ajustement."""
        converted = frame.copy()
        for factor, middle, half_range in self._coded_factors():
            converted[factor] = (
                0.0
                if abs(half_range) <= 1e-12
                else (pd.to_numeric(converted[factor]) - middle) / half_range
            )
        return converted

    def model_to_physical(self, frame: pd.DataFrame) -> pd.DataFrame:
        converted = frame.copy()
        for factor, middle, half_range in self._coded_factors():
            converted[factor] = middle + pd.to_numeric(converted[factor]) * half_range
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

    def predict_physical(
        self, frame: pd.DataFrame, alpha: float = 0.05, future_n: int = 1
    ) -> pd.DataFrame:
        """Prédit à partir de réglages saisis dans les unités atelier.

        ``obs_ci_*`` encadre un futur essai, ou la moyenne de ``future_n`` futurs essais.
        """
        internal = self._to_internal_prediction_frame(self.physical_to_model(frame))
        prediction = self._prediction_summary(internal, alpha, future_n)
        return pd.concat([frame.reset_index(drop=True), prediction], axis=1)


def fit_on_best_scale(data: pd.DataFrame, *, config: AnalysisConfig, **options: Any) -> DOEModelResult:
    """Ajuste le modèle, sur une échelle multiplicative si une simulation est nettement mieux prévue ainsi.

    Une contrainte, une flèche ou une masse sont des produits de puissances des dimensions : leur
    logarithme suit un modèle simple, et la prévision ne peut plus être négative. Le choix se fait sur
    l'erreur des calculs cachés au modèle, dans l'unité de la réponse.
    """
    result = fit_doe_model(data, config=config, **options)
    values = result.clean_original[result.response].to_numpy(dtype=float)
    error = result.fit_statistics["Erreur_prevision"]
    if not config.deterministic or np.min(values) <= 0 or not error > 1e-6 * np.ptp(values):
        return result
    other = fit_doe_model(data, config=replace(config, transform="log"), **options)
    if result.predicts_below_zero():
        # L'échelle ordinaire annonce des valeurs que la réponse ne prend jamais : à erreur égale ou plus
        # faible, le logarithme est préféré, sans exiger un gain net. Un seul degré de liberté ne compare rien.
        return other if result.model.df_resid >= 2 and other.fit_statistics["Erreur_prevision"] <= error else result
    # En dessous de 20 % de gain, on garde l'échelle ordinaire, plus simple à lire.
    if not other.fit_statistics["Erreur_prevision"] < 0.8 * error:
        return result
    return other if _log_scale_holds(result, values) else result


def _checkable_runs(leverage: np.ndarray, config: AnalysisConfig) -> np.ndarray | None:
    """Essais que les autres permettent de prévoir, ou ``None`` si l'erreur de prévision n'est pas mesurable.

    En simulation, quelques calculs peuvent être seuls à fixer un terme, comme le centre pour les courbures :
    le modèle y passe exactement. Les autres suffisent à mesurer l'erreur, s'ils sont au moins neuf sur dix.
    Avec de vrais essais, on s'en tient à l'usage : pas de R² prédit.
    """
    checkable = 1.0 - leverage > 1e-10
    return checkable if checkable.all() or (
        config.deterministic and np.sum(~checkable) <= max(1, len(checkable) // 10)
    ) else None


def _log_scale_holds(result: DOEModelResult, values: np.ndarray) -> bool:
    """Vrai si l'échelle logarithme reste la meilleure quel que soit le calcul retiré.

    Avec 8 ou 9 calculs, ce choix peut tenir à un seul point, ou ne pas pouvoir se vérifier du tout.
    """
    exog = np.asarray(result.model.model.exog, dtype=float)
    checkable = _checkable_runs(np.diag(exog @ np.linalg.pinv(exog)), result.config)
    if checkable is None:
        return False
    for removed in np.flatnonzero(checkable):
        kept = np.arange(len(values)) != removed
        x, y = exog[kept], values[kept]
        if np.linalg.matrix_rank(x) < x.shape[1]:
            return False
        hat = x @ np.linalg.pinv(x)
        others = 1.0 - np.diag(hat) > 1e-10
        # Retirer un calcul en rend parfois un autre invérifiable : la majorité doit rester contrôlée,
        # et un seul degré de liberté ne suffit pas à comparer deux échelles.
        if np.mean(others) <= 0.5 or len(y) - x.shape[1] < 2:
            return False
        free = 1.0 - np.diag(hat)[others]
        ordinary = (y - hat @ y)[others] / free
        logs = np.log(y)
        multiplicative = y[others] - np.exp(logs[others] - (logs - hat @ logs)[others] / free)
        if not np.sum(multiplicative**2) < np.sum(ordinary**2):
            return False
    return True


def _satterthwaite(first: np.ndarray, first_df: int, second: np.ndarray, second_df: int) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (first + second) ** 2 / (first**2 / first_df + second**2 / second_df)


def apply_transform(values: np.ndarray, transform: str | float | None) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if transform in _LINEAR_TRANSFORMS:
        return values
    if np.nanmin(values) <= 0:
        raise ValueError("Cette transformation exige des mesures strictement positives.")
    if transform in ("log", 0, 0.0):
        return np.log(values)
    return values ** float(transform)


def inverse_transform(values: np.ndarray, transform: str | float | None) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if transform in _LINEAR_TRANSFORMS:
        return values
    if transform in ("log", 0, 0.0):
        return np.exp(values)
    # Hors du domaine de la puissance, la valeur n'existe pas dans l'unité d'origine.
    return np.where(values > 0, np.where(values > 0, values, 1.0) ** (1.0 / float(transform)), np.nan)


def _standard_terms(factors: list[str], quantitative: set[str], config: AnalysisConfig) -> list[Term]:
    mixture = set(config.mixture_factors)
    # Les proportions somment à 1 : l'effet seul d'un réglage de procédé est déjà contenu
    # dans ses interactions avec les composants.
    terms: list[Term] = [
        (name,) for name in factors if not mixture or name in mixture or not config.include_interactions
    ]
    if config.include_interactions:
        terms.extend(combinations(factors, 2))
    if config.include_quadratic:
        terms.extend(
            (name, name)
            for name in factors
            if name in quantitative and name not in config.mixture_factors
        )
    return terms


def _normalize_terms(terms: list[Term], factors: list[str], categorical: set[str]) -> list[Term]:
    """Met chaque terme dans l'ordre des facteurs, sans doublon, du plus simple au plus élevé."""
    normalized: list[Term] = []
    for term in terms:
        term = (term,) if isinstance(term, str) else tuple(term)
        unknown = [name for name in term if name not in factors]
        if unknown or not term:
            raise ValueError(f"Terme inconnu dans le modèle : {' × '.join(term) or 'vide'}")
        if any(term.count(name) > 1 for name in term if name in categorical):
            raise ValueError("Un facteur catégoriel ne peut pas être élevé au carré.")
        ordered = tuple(sorted(term, key=factors.index))
        if ordered not in normalized:
            normalized.append(ordered)
    return sorted(normalized, key=lambda term: (len(term), len(set(term)) < len(term)))


def _term_formula(term: Term, names: dict[str, str], categorical: set[str]) -> str:
    pieces = []
    for name in dict.fromkeys(term):
        power = term.count(name)
        if name in categorical:
            pieces.append(f"C({names[name]}, Sum)")
        elif power > 1:
            pieces.append(f"I({names[name]} ** {power})")
        else:
            pieces.append(names[name])
    return ":".join(pieces)


def _display_name(value: str, display: dict[str, str]) -> str:
    """Remplace les noms techniques d'une colonne par les noms des facteurs."""

    def piece(text: str) -> str:
        match = re.fullmatch(r"C\((\w+), Sum\)(?:\[S\.(.*)\])?", text)
        if match:
            name = display[match.group(1)]
            return name if match.group(2) is None else f"{name}[{match.group(2)}]"
        match = re.fullmatch(r"I\((\w+) \*\* (\d+)\)", text)
        if match:
            return display[match.group(1)] + {"2": "²", "3": "³"}.get(match.group(2), f"^{match.group(2)}")
        return display.get(text, text)

    return ":".join(piece(text) for text in value.split(":"))


def _coefficient_table(
    result: OLS, labels: list[str], errors: np.ndarray, degrees: np.ndarray, alpha: float
) -> pd.DataFrame:
    params = np.asarray(result.params, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_values = params / errors
    p_values = 2 * stats.t.sf(np.abs(t_values), degrees)
    margin = stats.t.ppf(1 - alpha / 2, degrees) * errors
    level = int(round((1 - alpha) * 100))
    table = pd.DataFrame(
        {
            "Terme": labels,
            "Coefficient": params,
            "Erreur_type": errors,
            "t": t_values,
            "p": p_values,
            f"IC_{level}_bas": params - margin,
            f"IC_{level}_haut": params + margin,
        }
    )
    table["Effet_2xCoef"] = np.where(table["Terme"].eq("Intercept"), np.nan, 2.0 * params)
    residual_df = float(result.df_resid)
    # Avec deux erreurs, on ramène chaque test à la même échelle pour pouvoir les comparer.
    table["Effet_standardise"] = np.where(
        degrees == residual_df,
        t_values,
        np.sign(params) * stats.t.isf(np.clip(p_values / 2, 1e-300, 0.5), max(residual_df, 1.0)),
    )
    valid = bool(np.isfinite(p_values).any())
    table["Significatif"] = (table["p"] <= alpha) if valid else False
    table["Tests_valides"] = valid
    return table


def _sum_of_squares(result: OLS, columns: list[int]) -> float:
    """Somme des carrés ajustée d'un terme : ce que le modèle perd si on le retire."""
    values = np.asarray(result.params, dtype=float)[columns]
    covariance = np.asarray(result.normalized_cov_params)[np.ix_(columns, columns)]
    return float(values @ np.linalg.solve(covariance, values))


def _anova_row(source: str, square: float, df: int, error: float, error_df: float) -> dict[str, Any]:
    usable = error_df > 0 and np.isfinite(error)
    mean_square = square / df
    f_value = mean_square / error if usable and error > 0 else (np.inf if usable else np.nan)
    return {
        "Source": source,
        "Somme_carres": square,
        "DDL": df,
        "Carre_moyen": mean_square,
        "F": f_value,
        "p": float(stats.f.sf(f_value, df, error_df)) if usable else np.nan,
        "DDL_erreur": error_df,
    }


def _split_plot_errors(result: OLS, plots: pd.Series) -> tuple[SplitPlotErrors, np.ndarray]:
    exog = np.asarray(result.model.exog, dtype=float)
    indicator = pd.get_dummies(plots).to_numpy(dtype=float)
    basis, _ = np.linalg.qr(exog)
    remainder = indicator - basis @ (basis.T @ indicator)
    left, singular, _ = np.linalg.svd(remainder, full_matrices=False)
    left = left[:, singular > 1e-8]
    residuals = np.asarray(result.resid, dtype=float)
    whole_df = left.shape[1]
    whole_ss = float(np.sum((left.T @ residuals) ** 2))
    sub_df = int(round(float(result.df_resid))) - whole_df
    sub_ss = max(0.0, float(residuals @ residuals) - whole_ss)
    size = float(np.sum((left.T @ indicator) ** 2) / whole_df) if whole_df else np.nan
    errors = SplitPlotErrors(
        whole_ms=whole_ss / whole_df if whole_df else np.nan,
        whole_df=whole_df,
        sub_ms=sub_ss / sub_df if sub_df > 0 else np.nan,
        sub_df=sub_df,
        plot_size=size,
    )
    return errors, indicator


def _is_balanced(exog: np.ndarray, indicator: np.ndarray, shares: np.ndarray) -> bool:
    """Vrai si chaque coefficient dépend d'une seule des deux erreurs, avec un test F exact."""
    sizes = indicator.sum(axis=0)
    if sizes.min() != sizes.max() or np.any((shares > 1e-8) & (shares < 1 - 1e-8)):
        return False
    basis, _ = np.linalg.qr(exog)
    moved = indicator @ (indicator.T @ basis)
    return bool(np.allclose(moved, basis @ (basis.T @ moved), atol=1e-8 * sizes.max()))


def _within_plots(result: OLS, indicator: np.ndarray) -> RegressionResults:
    """Même modèle, chaque réglage difficile ayant son propre niveau : reste l'erreur entre essais."""
    exog = np.asarray(result.model.exog, dtype=float)
    basis, _ = np.linalg.qr(exog)
    remainder = indicator - basis @ (basis.T @ indicator)
    left, singular, _ = np.linalg.svd(remainder, full_matrices=False)
    return OLS(result.model.endog, np.column_stack([exog, left[:, singular > 1e-8]])).fit()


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
        # Des répétitions strictement identiques ne mesurent aucune erreur : pas de test possible.
        total = float(np.sum((data[response_internal] - data[response_internal].mean()) ** 2))
        if lack_of_fit_df > 0 and pure_error_ss > 1e-12 * total:
            lof_ms = lack_of_fit_ss / lack_of_fit_df
            f_value = lof_ms / pure_ms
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


# Écart au milieu, en part de la demi-plage, en dessous duquel un réglage est un centre arrondi.
_CENTER_TOLERANCE = 0.2


def _center_points(data: pd.DataFrame, quantitative: list[str]) -> np.ndarray | None:
    """Repère les points centraux d'un plan codé à deux niveaux, ou ``None`` pour un autre plan.

    Un centre réglé à 62 au lieu de 62,5 reste un centre. Un facteur qui n'a que deux valeurs
    possibles, comme un nombre d'élastiques, n'a pas de milieu : les autres suffisent à le repérer.
    """
    if not quantitative:
        return None
    matrix = data[quantitative].to_numpy(dtype=float)
    ends = np.isclose(np.abs(matrix), 1.0, atol=1e-9)
    corner = ends.all(axis=1)
    has_middle = ~ends.all(axis=0)
    if not has_middle.any():
        return None
    center = np.all(np.abs(matrix[:, has_middle]) <= _CENTER_TOLERANCE, axis=1)
    if not center.any() or not np.all(center | corner):
        return None
    return center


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
    factor_metadata = factor_metadata or {}
    if model_units not in {"physical", "coded"}:
        raise ValueError("model_units doit valoir 'physical' ou 'coded'.")
    categorical = set(categorical_factors or [])
    quantitative = set(factors) - categorical
    if config.mixture_factors and categorical:
        raise ValueError("Un plan de mélange accepte uniquement des facteurs quantitatifs.")

    extra = [
        name for name in (config.block_column, config.whole_plot_column, *config.covariates) if name
    ]
    required = [response, *factors, *extra]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {', '.join(missing)}")

    # Le numéro d'essai suit les données : il reste juste quand un essai manque.
    kept_columns = [*required, *(["RunOrder"] if "RunOrder" in data and "RunOrder" not in required else [])]
    clean_original = data[kept_columns].copy()
    for name in (response, *quantitative, *config.covariates):
        clean_original[name] = pd.to_numeric(clean_original[name], errors="coerce")
    clean_original = clean_original.dropna().reset_index(drop=True)
    if len(clean_original) < 4:
        raise ValueError("Au moins quatre observations complètes sont nécessaires.")

    names = {factor: f"X{index + 1}" for index, factor in enumerate(factors)}
    mapping = {**names, response: "Y"}
    mapping.update({name: f"Cov{index + 1}" for index, name in enumerate(config.covariates)})
    if config.block_column:
        mapping[config.block_column] = _BLOCK
    if config.whole_plot_column:
        mapping[config.whole_plot_column] = "WholePlot"
    internal = clean_original.rename(columns=mapping)
    display = {value: key for key, value in mapping.items()}
    display[_CURVATURE] = CURVATURE_LABEL
    internal["Y"] = apply_transform(internal["Y"].to_numpy(), config.transform)

    terms = _normalize_terms(
        config.terms if config.terms is not None else _standard_terms(factors, quantitative, config),
        factors,
        categorical,
    )
    # Les termes sont examinés dans cet ordre : un terme confondu avec un précédent est retiré.
    pieces: list[tuple[str, Term | None]] = [(mapping[name], None) for name in config.covariates]
    if config.block_column and internal[_BLOCK].nunique() > 1:
        pieces.append((f"C({_BLOCK}, Sum)", None))
    used = {name for term in terms for name in term}
    pieces += [
        (_term_formula(term, names, categorical), term)
        for term in terms
        # Un facteur resté sur un seul niveau dans les essais réalisés n'est pas estimable.
        if all(internal[names[name]].nunique() > 1 for name in term)
    ]
    dropped = [
        _display_name(_term_formula(term, names, categorical), display)
        for term in terms
        if any(internal[names[name]].nunique() < 2 for name in term)
    ]
    quantitative_internal = [names[name] for name in factors if name in quantitative]
    has_square = any(len(set(term)) < len(term) for term in terms)
    center = _center_points(internal, quantitative_internal) if model_units == "coded" else None
    use_curvature = config.curvature is True or (
        config.curvature == "auto" and not has_square and not config.mixture_factors
    )
    if use_curvature and center is not None and (used & quantitative):
        internal[_CURVATURE] = center.astype(float)
        pieces.append((_CURVATURE, None))

    intercept = "0" if config.mixture_factors else "1"
    full = dmatrix(" + ".join([intercept, *(text for text, _ in pieces)]), internal)
    matrix = np.asarray(full, dtype=float)
    slices = full.design_info.term_name_slices
    kept = np.empty((len(internal), 0)) if config.mixture_factors else np.ones((len(internal), 1))
    retained: list[tuple[str, Term | None]] = []
    for text, term in pieces:
        columns = matrix[:, slices[text]]
        candidate = np.column_stack([kept, columns])
        if np.linalg.matrix_rank(candidate, tol=1e-8 * np.sqrt(candidate.shape[0])) == candidate.shape[1]:
            kept = candidate
            retained.append((text, term))
        else:
            dropped.append(_display_name(text, display))
    rhs = " + ".join([intercept, *(text for text, _ in retained)])
    design = dmatrix(rhs, internal)
    design_info = design.design_info
    model = OLS(
        internal["Y"].to_numpy(dtype=float),
        pd.DataFrame(np.asarray(design), columns=design_info.column_names),
    ).fit()
    params = np.asarray(model.params, dtype=float)
    exog = np.asarray(model.model.exog, dtype=float)
    unscaled = np.asarray(model.normalized_cov_params, dtype=float)
    residual_df = float(model.df_resid)
    labels = [_display_name(name, display) for name in design_info.column_names]

    warnings: list[str] = []
    if dropped:
        warnings.append(
            "Termes retirés car ils ne peuvent pas être séparés des autres avec ces essais : "
            + ", ".join(dict.fromkeys(dropped)) + "."
        )

    if use_curvature and center is None and model_units == "coded" and quantitative_internal:
        corner = np.isclose(np.abs(internal[quantitative_internal].to_numpy(float)), 1.0, atol=1e-9).all(axis=1)
        # Un plan surtout fait de sommets est un plan à deux niveaux : le reste devrait être au centre.
        if 0.5 <= corner.mean() < 1:
            warnings.append(
                f"{int((~corner).sum())} essais ne sont ni aux extrêmes des plages, ni au centre. Le modèle les "
                "traite comme les autres : si la réponse est courbe, cette courbure passe dans l'erreur."
                if (~corner).sum() > 1
                else "Un essai n'est ni aux extrêmes des plages, ni au centre. Le modèle le traite comme les "
                "autres : si la réponse est courbe, cette courbure passe dans l'erreur."
            )

    split_plot = covariance_whole = None
    covariance_sub = unscaled
    if residual_df > 0:
        coefficient_variance = np.diag(unscaled) * float(model.mse_resid)
        degrees = np.full(len(params), residual_df)
    else:
        coefficient_variance = np.full(len(params), np.nan)
        degrees = np.full(len(params), np.nan)
    whole_columns: set[int] = set()
    error_model = model
    if config.whole_plot_column and config.hard_factors:
        split_plot, indicator = _split_plot_errors(model, internal["WholePlot"])
        half = unscaled @ exog.T @ indicator
        # Part de chaque coefficient qui se joue entre les réglages difficiles : 0, 1 ou un mélange.
        size = split_plot.plot_size if split_plot.whole_df > 0 else indicator.sum(axis=0).mean()
        shares = np.einsum("ij,ij->i", half, half) / np.diag(unscaled) / size
        testable = split_plot.whole_df > 0 and split_plot.sub_df > 0
        if split_plot.sub_df > 0:
            error_model = _within_plots(model, indicator)
        if testable and not _is_balanced(exog, indicator, shares):
            split_plot.mixed = fit_mixed(exog, internal["Y"].to_numpy(dtype=float), indicator)
        if split_plot.mixed is not None:
            mixed = split_plot.mixed
            params = mixed.params
            model = RegressionResults(
                model.model, pd.Series(params, index=design_info.column_names), unscaled
            )
            coefficient_variance, degrees = mixed.variance(np.eye(len(params)))
            covariance_sub = covariance_whole = None
        else:
            whole_columns = set(np.flatnonzero(~(shares <= 1e-8)))
            if testable:
                shared = half @ half.T / split_plot.plot_size
                if split_plot.plot_variance > 0:
                    covariance_sub, covariance_whole = unscaled - shared, shared
                else:
                    covariance_whole = np.zeros_like(shared)
            else:
                covariance_whole = np.zeros_like(unscaled)
                warnings.append(
                    "Aucune conclusion fiable sur les facteurs difficiles à changer : chacun de leurs "
                    "réglages doit être refait au moins deux fois, après un vrai changement de réglage."
                )
            is_whole = np.array([index in whole_columns for index in range(len(params))])
            coefficient_variance = np.diag(unscaled) * np.where(
                is_whole, split_plot.whole_ms, split_plot.sub_ms
            )
            degrees = np.where(is_whole, split_plot.whole_df, split_plot.sub_df).astype(float)
            degrees[degrees <= 0] = np.nan

    coefficients = _coefficient_table(
        model, labels, np.sqrt(coefficient_variance), degrees, config.alpha
    )

    rows = []
    linear = [
        design_info.term_name_slices[text].start
        for text, term in retained
        if term is not None and len(term) == 1 and term[0] in config.mixture_factors
    ]
    if linear:
        # Une proportion ne peut pas varier seule : comparer son coefficient à zéro n'a pas de
        # sens. On teste si les composants donnent tous la même réponse.
        coefficients.loc[linear, ["t", "p", "Effet_2xCoef", "Effet_standardise"]] = np.nan
        coefficients.loc[linear, "Significatif"] = False
    if len(linear) > 1:
        contrast = np.eye(len(linear))[1:] - np.eye(len(linear))[:1]
        difference = contrast @ params[linear]
        square = float(
            difference
            @ np.linalg.solve(contrast @ unscaled[np.ix_(linear, linear)] @ contrast.T, difference)
        )
        rows.append(_anova_row("Composants (linéaire)", square, len(linear) - 1, model.mse_resid, residual_df))
    for text, _ in retained:
        if design_info.term_name_slices[text].start in linear:
            continue
        position = design_info.term_name_slices[text]
        columns = list(range(position.start, position.stop))
        if split_plot is not None and split_plot.mixed is not None:
            # Les deux erreurs se mélangent : une somme de carrés seule ne mène plus au test F.
            f_value, error_df = split_plot.mixed.f_test(columns)
            rows.append(
                {
                    "Source": _display_name(text, display),
                    "Somme_carres": np.nan,
                    "DDL": len(columns),
                    "Carre_moyen": np.nan,
                    "F": f_value,
                    "p": float(stats.f.sf(f_value, len(columns), error_df)),
                    "DDL_erreur": error_df,
                }
            )
            continue
        square = _sum_of_squares(model, columns)
        error, error_df = float(model.mse_resid) if residual_df > 0 else np.nan, residual_df
        if split_plot is not None:
            whole = not whole_columns.isdisjoint(columns)
            error = split_plot.whole_ms if whole else split_plot.sub_ms
            error_df = split_plot.whole_df if whole else split_plot.sub_df
        rows.append(_anova_row(_display_name(text, display), square, len(columns), error, error_df))
    y = internal["Y"].to_numpy(dtype=float)
    total = float(np.sum((y - y.mean()) ** 2))
    if split_plot is not None:
        error_rows = [
            ("Erreur entre réglages difficiles", split_plot.whole_ms, split_plot.whole_df),
            ("Erreur entre essais", split_plot.sub_ms, split_plot.sub_df),
        ]
    else:
        error_rows = [("Erreur résiduelle", float(model.mse_resid) if residual_df > 0 else np.nan, residual_df)]
    for label, mean_square, error_df in error_rows:
        rows.append(
            {
                "Source": label,
                "Somme_carres": mean_square * error_df,
                "DDL": error_df,
                "Carre_moyen": mean_square,
                "F": np.nan,
                "p": np.nan,
            }
        )
    columns = ["Source", "Somme_carres", "DDL", "Carre_moyen", "F", "p"]
    if split_plot is not None:
        # Chaque test a sa propre erreur : on montre sur combien de degrés de liberté il repose.
        columns.append("DDL_erreur")
    anova = pd.DataFrame(rows, columns=columns)
    lenth = None
    if residual_df <= 0:
        warnings.append(
            "Le modèle est saturé : aucun essai ne reste pour mesurer l'erreur. Les valeurs p, "
            "intervalles, diagnostics et R² prédit sont masqués. Ajoutez des répétitions ou "
            "réduisez le nombre de termes."
        )
        anova = anova.iloc[0:0]
        lenth = _lenth_from_model(exog, params, labels, config)
        if lenth is not None:
            warnings.append(
                "Sans répétition, les effets importants sont repérés par la méthode de Lenth. "
                "Traitez-les comme des pistes à confirmer."
            )

    leverage = np.einsum("ij,jk,ik->i", exog, unscaled, exog)
    residuals = np.asarray(model.resid, dtype=float)
    press = predicted_r2 = np.nan
    checkable = _checkable_runs(leverage, config)
    if residual_df > 0 and checkable is not None:
        hidden_errors = residuals[checkable] / (1.0 - leverage[checkable])
        press = float(np.sum(hidden_errors**2))
        spread = total if checkable.all() else float(np.sum((y[checkable] - y[checkable].mean()) ** 2))
        predicted_r2 = 1.0 - press / spread if spread > 1e-12 else np.nan
        if not checkable.all():
            warnings.append(
                (
                    "Un calcul, seul de son genre dans ce plan, ne peut pas être vérifié par les autres. "
                    if np.sum(~checkable) == 1
                    else f"{np.sum(~checkable)} calculs, seuls de leur genre dans ce plan, ne peuvent pas être "
                    "vérifiés par les autres. "
                )
                + "L'erreur de prévision est mesurée sur tous les autres calculs."
            )
    model_error = float(np.sqrt(press / checkable.sum())) if np.isfinite(press) else np.nan
    prediction_error = model_error
    if np.isfinite(press) and config.transform not in _LINEAR_TRANSFORMS:
        # Même erreur, dans l'unité de la réponse.
        hidden = inverse_transform(y[checkable] - hidden_errors, config.transform)
        prediction_error = float(
            np.sqrt(np.mean((inverse_transform(y[checkable], config.transform) - hidden) ** 2))
        )
    r_squared = 1.0 - float(residuals @ residuals) / total if total > 1e-12 else np.nan
    mean_square_error = split_plot.run_variance if split_plot is not None else (
        float(model.mse_resid) if residual_df > 0 else np.nan
    )
    fit_statistics = {
        "N": float(model.nobs),
        "R2": r_squared,
        "R2_ajuste": 1.0 - float(model.mse_resid) / (total / (len(y) - 1))
        if residual_df > 0 and total > 1e-12
        else np.nan,
        "R2_predit": predicted_r2,
        "PRESS": press,
        "RMSE": float(np.sqrt(mean_square_error)),
        "Erreur_prevision": prediction_error,
        "Erreur_modele": model_error,
        "AIC": float(model.aic),
        "BIC": float(model.bic),
        "DDL_residuels": residual_df,
        "Rang_X": float(exog.shape[1]),
        "Colonnes_X": float(exog.shape[1]),
        "Condition_number": float(np.linalg.cond(exog)),
        "Tests_valides": float(residual_df > 0),
        "Modele_sature": float(residual_df <= 0),
    }

    # Deux essais identiques placés dans des blocs différents ne sont pas de l'erreur pure.
    replicate_columns = [
        name
        for name in (*names.values(), *(mapping[name] for name in extra))
        if name in internal.columns
    ]
    lack_of_fit = _lack_of_fit_table(error_model, internal, replicate_columns, "Y")
    curvature = _curvature_test(internal, quantitative_internal, "Y")
    if has_square or split_plot is not None:
        # Le modèle contient déjà la courbure : la signaler comme un manque serait faux.
        # Avec deux erreurs, seul le terme de courbure du modèle est testé correctement.
        curvature = {**curvature, "available": False}
    if CURVATURE_LABEL in labels:
        line = coefficients[coefficients["Terme"] == CURVATURE_LABEL].iloc[0]
        curvature = {
            **curvature,
            "available": bool(np.isfinite(line["p"])),
            "reason": "",
            "n_center": int(center.sum()),
            "n_corner": int((~center).sum()),
            "mean_center": float(y[center].mean()),
            "mean_corner": float(y[~center].mean()),
            "difference": float(line["Coefficient"]),
            "t": float(line["t"]),
            "p": float(line["p"]),
        }

    if config.deterministic:
        _hide_tests(coefficients, anova, lack_of_fit)
        curvature = {**curvature, "available": False, "t": np.nan, "p": np.nan}
        fit_statistics["Tests_valides"] = 0.0
        lenth = None
        warnings = [text for text in warnings if "Lenth" not in text]
        warnings.append(
            "Résultats de simulation : un calcul relancé donne la même valeur, donc les valeurs p et "
            "les intervalles n'ont pas de sens ici. Jugez le modèle sur son erreur de prévision, avec "
            "des points de vérification calculés en dehors du plan."
        )
        for factor in factors:
            columns = [
                index
                for text, term in retained
                if term is not None and factor in term
                for index in range(*design_info.term_name_slices[text].indices(len(params)))
            ]
            if columns and np.all(np.abs(params[columns]) <= 1e-9 * float(np.ptp(y))):
                warnings.append(
                    f"« {factor} » n'a aucun effet sur le résultat. Vérifiez que ce réglage est bien "
                    "transmis au calcul."
                )

    return DOEModelResult(
        model=model,
        formula=f"{response} ~ " + " + ".join(_display_name(text, display) for text, _ in retained),
        response=response,
        factors=factors,
        quantitative_factors=[name for name in factors if name in quantitative],
        categorical_factors=[name for name in factors if name in categorical],
        original_to_internal=mapping,
        internal_to_original={value: key for key, value in mapping.items()},
        clean_original=clean_original,
        clean_internal=internal,
        anova=anova,
        coefficients=coefficients,
        fit_statistics=fit_statistics,
        lack_of_fit=lack_of_fit,
        curvature=curvature,
        model_units=model_units,
        factor_metadata=factor_metadata,
        warnings=warnings,
        terms=[term for _, term in retained if term is not None],
        dropped_terms=list(dict.fromkeys(dropped)),
        transform=config.transform,
        lenth=lenth,
        split_plot=split_plot,
        config=config,
        design_info=design_info,
        covariance_sub=covariance_sub,
        covariance_whole=covariance_whole,
        error_model=error_model,
    )


def _hide_tests(coefficients: pd.DataFrame, anova: pd.DataFrame, lack_of_fit: pd.DataFrame) -> None:
    """Efface les tests statistiques, sans objet quand il n'y a pas d'erreur de mesure."""
    intervals = [name for name in coefficients if name.startswith("IC_")]
    coefficients[["Erreur_type", "t", "p", "Effet_standardise", *intervals]] = np.nan
    coefficients[["Significatif", "Tests_valides"]] = False
    for table in (anova, lack_of_fit):
        table[["F", "p"]] = np.nan


def _lenth_from_model(
    exog: np.ndarray, params: np.ndarray, labels: list[str], config: AnalysisConfig
) -> LenthResult | None:
    """Méthode de Lenth, valable si les effets sont indépendants et de même précision."""
    columns = [
        index
        for index, label in enumerate(labels)
        if label not in ("Intercept", CURVATURE_LABEL) and not label.startswith(f"{config.block_column}[")
    ]
    selected = exog[:, columns]
    gram = selected.T @ selected
    if len(columns) < 5 or not np.allclose(gram, gram[0, 0] * np.eye(len(columns)), atol=1e-8):
        return None
    effects = {labels[index]: 2.0 * params[index] for index in columns}
    return lenth_analysis(effects, alpha=config.alpha)


def _is_removable(term: Term, terms: list[Term]) -> bool:
    """Un terme reste tant qu'un terme plus élevé le contient."""
    return not any(
        other != term and all(other.count(name) >= term.count(name) for name in term)
        for other in terms
    )


def select_terms(
    data: pd.DataFrame,
    *,
    response: str,
    factors: list[str],
    config: AnalysisConfig | None = None,
    alpha_to_remove: float = 0.10,
    **options: Any,
) -> DOEModelResult:
    """Retire un à un les termes les moins utiles en respectant la hiérarchie."""
    config = config or AnalysisConfig()
    result = fit_doe_model(data, response=response, factors=factors, config=config, **options)
    considered = len(result.terms)
    if result.lenth is not None:
        chosen = [
            term
            for term in result.terms
            if result.lenth.is_significant(":".join(_plain_term(term)))
        ]
        kept = [
            term
            for term in result.terms
            if any(all(other.count(name) >= term.count(name) for name in term) for other in chosen)
        ]
        if not kept:
            return result
        result = fit_doe_model(
            data, response=response, factors=factors, config=replace(config, terms=kept), **options
        )
    while result.fit_statistics["DDL_residuels"] > 0 and len(result.terms) > 1:
        p_values = _term_p_values(result)
        removable = [
            term
            for term in result.terms
            if _is_removable(term, result.terms) and p_values[term] > alpha_to_remove
        ]
        if not removable:
            break
        weakest = max(removable, key=p_values.__getitem__)
        remaining = [term for term in result.terms if term != weakest]
        result = fit_doe_model(
            data, response=response, factors=factors, config=replace(config, terms=remaining), **options
        )
    if len(result.terms) < considered:
        result.warnings.append(
            f"{considered - len(result.terms)} terme(s) sur {considered} ont été retirés "
            "automatiquement. Même sur des mesures sans aucun effet, ce tri en garde souvent un : "
            "confirmez les effets retenus par de nouveaux essais."
        )
    return result


def _plain_term(term: Term) -> list[str]:
    return [
        name + {1: "", 2: "²", 3: "³"}.get(term.count(name), f"^{term.count(name)}")
        for name in dict.fromkeys(term)
    ]


def _term_p_values(result: DOEModelResult) -> dict[Term, float]:
    table = result.anova.set_index("Source")["p"]
    # Les composants d'un mélange n'ont pas de test individuel et restent toujours dans le modèle.
    return {term: float(table.get(":".join(_plain_term(term)), 0.0)) for term in result.terms}


@dataclass(slots=True)
class BoxCoxResult:
    best: float
    low: float
    high: float
    recommended: str | float | None


def box_cox(result: DOEModelResult, confidence: float = 0.95) -> BoxCoxResult:
    """Puissance de la réponse qui rend le modèle le plus simple, avec son intervalle."""
    y = result.clean_original[result.response].to_numpy(dtype=float)
    if np.min(y) <= 0:
        raise ValueError("La méthode de Box-Cox exige des mesures strictement positives.")
    if float(result.model.df_resid) <= 0:
        raise ValueError("La méthode de Box-Cox exige un modèle non saturé.")
    basis, _ = np.linalg.qr(np.asarray(result.model.model.exog, dtype=float))
    geometric = float(np.exp(np.mean(np.log(y))))
    powers = np.round(np.arange(-300, 301) / 100, 2)

    logs = np.log(y / geometric)
    scaled = np.array(
        [logs if power == 0 else (np.exp(power * logs) - 1.0) / power for power in powers]
    )
    residuals = scaled - (scaled @ basis) @ basis.T
    errors = np.sum(residuals**2, axis=1)
    if errors.min() <= 1e-20:
        raise ValueError("Le modèle passe déjà exactement par toutes les mesures.")
    likelihood = -0.5 * len(y) * np.log(errors)
    inside = powers[likelihood >= likelihood.max() - stats.chi2.ppf(confidence, 1) / 2]
    best, low, high = float(powers[likelihood.argmax()]), float(inside.min()), float(inside.max())
    recommended: str | float | None = None
    if not low <= 1 <= high:
        usual = [value for value in (0.0, 0.5, -0.5, -1.0, 2.0, -2.0) if low <= value <= high]
        value = min(usual, key=lambda candidate: abs(candidate - best)) if usual else best
        recommended = "log" if value == 0 else value
    return BoxCoxResult(best, low, high, recommended)


def verification_errors(result: DOEModelResult, data: pd.DataFrame) -> pd.DataFrame:
    """Écart entre le modèle et des essais ou calculs qui n'ont pas servi à l'ajuster."""
    table = result.predict_physical(data[result.factors].reset_index(drop=True))[
        [*result.factors, "mean"]
    ].rename(columns={"mean": "Prevision"})
    observed = pd.to_numeric(data[result.response]).to_numpy(dtype=float)
    table["Mesure"] = observed
    table["Ecart"] = table["Prevision"] - observed
    with np.errstate(divide="ignore", invalid="ignore"):
        table["Ecart_pourcent"] = np.where(
            observed != 0, 100 * table["Ecart"].abs() / np.abs(observed), np.nan
        )
    return table
