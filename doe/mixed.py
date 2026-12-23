"""Modèle à deux erreurs : une par réglage des facteurs difficiles, une par essai.

Sert quand le plan n'est pas équilibré (mesure manquante, groupes inégaux, surface de
réponse). Les deux variances viennent du maximum de vraisemblance restreint (REML) et les
tests suivent la méthode de Kenward et Roger (Biometrics, 1997).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize


@dataclass(slots=True)
class MixedFit:
    """Ajustement ``y = X·params + réglage + essai``."""

    params: np.ndarray
    plot_variance: float
    run_variance: float
    covariance: np.ndarray
    adjusted_covariance: np.ndarray
    slopes: np.ndarray
    variance_covariance: np.ndarray

    def variance(self, rows: np.ndarray, extra: tuple[float, float] = (0.0, 0.0)):
        """Variance de ``rows·params`` et degrés de liberté.

        ``extra`` ajoute des parts de la variance entre réglages et de celle entre essais,
        pour prévoir un futur essai.
        """
        rows = np.atleast_2d(rows)
        added = extra[0] * self.plot_variance + extra[1] * self.run_variance
        plain = np.einsum("ij,jk,ik->i", rows, self.covariance, rows) + added
        adjusted = np.einsum("ij,jk,ik->i", rows, self.adjusted_covariance, rows) + added
        gradient = np.stack(
            [
                np.einsum("ij,jk,ik->i", rows, slope, rows) + part
                for slope, part in zip(self.slopes, extra)
            ],
            axis=1,
        )
        spread = np.einsum("ij,jk,ik->i", gradient, self.variance_covariance, gradient)
        with np.errstate(divide="ignore", invalid="ignore"):
            degrees = 2.0 * plain**2 / spread
        return adjusted, degrees

    def f_test(self, columns: list[int]) -> tuple[float, float]:
        """Test F de Kenward-Roger : tous les coefficients de ``columns`` sont nuls."""
        contrast = np.eye(len(self.params))[columns]
        size = len(columns)
        value = contrast @ self.params
        statistic = float(
            value @ np.linalg.solve(contrast @ self.adjusted_covariance @ contrast.T, value) / size
        )
        if size == 1:
            return statistic, float(self.variance(contrast)[1][0])
        inverse = np.linalg.inv(contrast @ self.covariance @ contrast.T)
        parts = [inverse @ contrast @ slope @ contrast.T for slope in self.slopes]
        first = second = 0.0
        for i, left in enumerate(parts):
            for j, right in enumerate(parts):
                weight = self.variance_covariance[i, j]
                first += weight * np.trace(left) * np.trace(right)
                second += weight * np.trace(left @ right)
        b = (first + 6 * second) / (2 * size)
        g = ((size + 1) * first - (size + 4) * second) / ((size + 2) * second)
        divisor = 3 * size + 2 * (1 - g)
        c1, c2, c3 = g / divisor, (size - g) / divisor, (size + 2 - g) / divisor
        expected = 1 / (1 - second / size)
        spread = (2 / size) * (1 + c1 * b) / ((1 - c2 * b) ** 2 * (1 - c3 * b))
        ratio = spread / (2 * expected**2)
        degrees = 4 + (size + 2) / (size * ratio - 1)
        return statistic * degrees / (expected * (degrees - 2)), float(degrees)


def _restricted_likelihood(ratio: float, values: np.ndarray, squares: np.ndarray) -> float:
    scale = 1.0 + ratio * values
    return float(np.log(scale).sum() + len(values) * np.log(np.sum(squares / scale)))


def _variances(exog: np.ndarray, y: np.ndarray, indicator: np.ndarray) -> tuple[float, float]:
    """Variances entre réglages et entre essais, par maximum de vraisemblance restreint."""
    full, _ = np.linalg.qr(exog, mode="complete")
    residual_space = full[:, exog.shape[1] :]
    values, vectors = np.linalg.eigh(residual_space.T @ indicator @ indicator.T @ residual_space)
    values = np.clip(values, 0.0, None)
    squares = (vectors.T @ (residual_space.T @ y)) ** 2
    if squares.sum() <= 1e-24 * max(float(y @ y), 1e-300):
        return 0.0, 0.0
    # La vraisemblance peut avoir deux sommets : on balaie large avant d'affiner.
    grid = np.concatenate([[0.0], np.logspace(-6, 8, 113)])
    scores = np.array([_restricted_likelihood(ratio, values, squares) for ratio in grid])
    best = int(scores.argmin())
    ratio = grid[best]
    if best > 0:
        low, high = np.log(grid[max(best - 1, 1)]), np.log(grid[min(best + 1, len(grid) - 1)])
        refined = optimize.minimize_scalar(
            lambda value: _restricted_likelihood(np.exp(value), values, squares),
            bounds=(low, high),
            method="bounded",
            options={"xatol": 1e-10},
        )
        ratio = float(np.exp(refined.x))
    run = float(np.sum(squares / (1.0 + ratio * values)) / len(values))
    return ratio * run, run


def fit_with_variances(
    exog: np.ndarray, y: np.ndarray, indicator: np.ndarray, plot_variance: float, run_variance: float
) -> MixedFit:
    """Ajuste les coefficients pour des variances données et prépare les tests."""
    parts = [indicator @ indicator.T, np.eye(len(exog))]
    inverse = np.linalg.inv(plot_variance * parts[0] + run_variance * parts[1])
    weighted = inverse @ exog
    covariance = np.linalg.inv(exog.T @ weighted)
    params = covariance @ (weighted.T @ y)
    first = [weighted.T @ part @ weighted for part in parts]
    products = [inverse @ part for part in parts]
    second = [[weighted.T @ a @ inverse @ b @ weighted for b in parts] for a in parts]
    information = np.empty((2, 2))
    for i in range(2):
        for j in range(2):
            information[i, j] = 0.5 * (
                np.sum(products[i] * products[j].T)
                - 2 * np.sum(covariance * second[i][j].T)
                + np.sum((covariance @ first[i]) * (covariance @ first[j]).T)
            )
    variance_covariance = np.linalg.inv(information)
    correction = sum(
        variance_covariance[i, j] * (second[i][j] - first[i] @ covariance @ first[j])
        for i in range(2)
        for j in range(2)
    )
    return MixedFit(
        params=params,
        plot_variance=plot_variance,
        run_variance=run_variance,
        covariance=covariance,
        adjusted_covariance=covariance + 2 * covariance @ correction @ covariance,
        slopes=np.array([covariance @ part @ covariance for part in first]),
        variance_covariance=variance_covariance,
    )


def fit_mixed(exog: np.ndarray, y: np.ndarray, indicator: np.ndarray) -> MixedFit | None:
    """Estime les deux variances puis les coefficients, ou ``None`` si le modèle est exact."""
    plot_variance, run_variance = _variances(exog, y, indicator)
    if run_variance <= 0:
        return None
    # Le calcul se fait à l'échelle de l'erreur, quelle que soit l'unité de la réponse.
    scale = np.sqrt(run_variance)
    fitted = fit_with_variances(exog, y / scale, indicator, plot_variance / run_variance, 1.0)
    fitted.params *= scale
    fitted.plot_variance, fitted.run_variance = plot_variance, run_variance
    fitted.covariance *= run_variance
    fitted.adjusted_covariance *= run_variance
    # Les pentes ne dépendent pas de l'unité, contrairement à l'incertitude des variances.
    fitted.variance_covariance *= run_variance**2
    return fitted


