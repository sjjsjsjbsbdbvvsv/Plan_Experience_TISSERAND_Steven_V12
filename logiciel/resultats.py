"""Résultats d'une étude, dans l'ordre de l'analyse : de l'ANOVA au réglage conseillé."""

from __future__ import annotations

import json
import re
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from plotly import graph_objects as go

from doe import (
    AnalysisConfig,
    ResponseGoal,
    analyze_interactions,
    assess_confirmation,
    compute_diagnostics,
    conclude,
    optimize_responses,
)
from doe.conclusions import CAREFUL, RELIABLE, _visible_terms, misses_an_effect, usual_error
from doe.designs import code_physical
from doe.formatting import distinct_digits, measure_text, useful_digits
from doe.interactions import CLEAR
from doe.modeling import _term_p_values, fit_on_best_scale, inverse_transform
from doe.optimization import prediction_bounds, score_settings
from doe.plots import (
    main_effects_plot,
    observed_vs_predicted,
    pareto_standardized_effects,
    residuals_four_in_one,
    response_surface,
)

from .etude import UserError, french, is_done, number, plain, runs_table, specs

ALPHA = 0.05
GOOD, NARROW, BAD, FREE = "Conforme", "De justesse", "Hors limite", "Sans limite"


class Analysis:
    """Modèles d'une étude dont chaque essai est mesuré ou déclaré impossible."""

    def __init__(self, study: dict[str, Any]) -> None:
        table = runs_table(study)
        empty = [
            index + 1 for index, run in enumerate(study["runs"]) if not is_done(run)
        ]
        if not study["runs"]:
            raise UserError("Choisissez d'abord un plan, puis saisissez les mesures.")
        if empty:
            listed = ", ".join(map(str, empty[:8])) + ("…" if len(empty) > 8 else "")
            raise UserError(
                f"Essai {listed} : il manque la mesure."
                if len(empty) == 1
                else f"Essais {listed} : il manque des mesures."
            )
        self.study = study
        self.table = table
        self.factors = [factor["name"] for factor in study["factors"]]
        self.models: dict[str, Any] = {}
        self.diagnostics: dict[str, Any] = {}
        self.conclusions: dict[str, Any] = {}
        self.can_simplify: dict[str, bool] = {}
        self._best: dict[str, Any] | None = None
        factor_specs = specs(study)
        coded = code_physical(table, factor_specs)
        metadata = study["plan"]["metadata"]
        model = metadata.get("model") or {}
        for response in study["responses"]:
            name = response["name"]
            count = int(table[name].notna().sum())
            if count < 4:
                raise UserError(f"« {name} » : il faut au moins quatre essais mesurés, il y en a {count}.")
            if table[name].nunique() < 2:
                advice = " Retirez-la dans « Décrire » pour analyser les autres." if len(study["responses"]) > 1 else ""
                raise UserError(
                    f"« {name} » : toutes les mesures sont identiques, il n'y a rien à analyser.{advice}"
                )
            config = AnalysisConfig(
                include_interactions=bool(model.get("include_interactions", True)),
                include_quadratic=bool(model.get("include_quadratic", False)),
                alpha=ALPHA,
                deterministic=bool(study["needs"]["simulation"]),
                hard_factors=[f["name"] for f in study["factors"] if f["hard"]]
                if metadata.get("split_plot")
                else [],
                whole_plot_column="WholePlot" if metadata.get("split_plot") else None,
                block_column="Block" if table["Block"].nunique() > 1 else None,
            )
            result = fit_on_best_scale(
                coded,
                response=name,
                factors=self.factors,
                categorical_factors=[item.name for item in factor_specs if item.kind == "categorical"],
                config=config,
                model_units="coded",
                factor_metadata={
                    item.name: {
                        "low": item.low, "high": item.high, "unit": item.unit, "levels": item.levels,
                    }
                    for item in factor_specs
                },  # fmt: skip
            )
            diagnostic = compute_diagnostics(result, alpha=ALPHA)
            useful = response.get("useful")
            useful = useful if useful and useful > 0 else None
            conclusion = conclude(result, diagnostic, unit=response["unit"], useful=useful)
            self.can_simplify[name] = conclusion.simplified is not None
            if conclusion.simplified is not None and study["simplified"].get(name):
                full, result = conclusion, conclusion.simplified
                diagnostic = compute_diagnostics(result, alpha=ALPHA)
                conclusion = conclude(result, diagnostic, unit=response["unit"], useful=useful)
                # Les réglages retirés gardent le jugement du modèle complet.
                known = {size.factor: size for size in full.sizes}
                conclusion.sizes = [
                    known[size.factor] if size.high != size.high else size for size in conclusion.sizes
                ]
                if set(conclusion.not_seen) == set(full.not_seen):
                    conclusion.unseen = full.unseen
            self._explain_missing(conclusion, result, count)
            self.models[name] = result
            self.diagnostics[name] = diagnostic
            self.conclusions[name] = conclusion

    def _explain_missing(self, conclusion: Any, result: Any, count: int) -> None:
        """Dit ce que coûtent les essais sans mesure."""
        absent = len(self.table) - count
        if not absent:
            return
        text = (
            "Un essai n'a pas de mesure" if absent == 1 else f"{absent} essais n'ont pas de mesure"
        ) + f" sur {len(self.table)}."
        if result.dropped_terms:
            text += " Certains effets ne peuvent plus être calculés : refaites ces essais si c'est possible."
        if conclusion.confidence == RELIABLE:
            conclusion.confidence_reasons = []
            conclusion.confidence = CAREFUL
        conclusion.confidence_reasons.append(text)

    # Les écrans, dans l'ordre de l'analyse ---------------------------------------------

    def report(self, response: str) -> dict[str, Any]:
        """Tout ce que montrent les étapes 1 à 4 : ANOVA, qualité, effets, interactions, pour une mesure."""
        if response not in self.models:
            raise UserError("Cette mesure n'existe pas dans l'étude.")
        result = self.models[response]
        conclusion = self.conclusions[response]
        return plain(
            {
                "response": response,
                "digits": self.digits(response),
                "summary": {
                    "confidence": conclusion.confidence,
                    "reasons": conclusion.confidence_reasons,
                    "findings": conclusion.findings,
                    "unseen": conclusion.unseen,
                    "interactions": conclusion.interactions,
                    "next_step": conclusion.next_step,
                    "ranking": conclusion.ranking,
                },
                "simplified": bool(self.study["simplified"].get(response)) and self.can_simplify[response],
                "can_simplify": self.can_simplify[response],
                "anova": self._anova(response),
                "effects": {
                    "useful": conclusion.useful,
                    "sizes": self._sizes(response),
                    "pareto": _figure(pareto_standardized_effects(result, ALPHA), self._labels()),
                    "main": _figure(
                        main_effects_plot(self.table, self.factors, response, model_result=result)
                    ),
                    "coefficients": self._coefficients(response),
                },
                "interactions": self._interactions(response),
                "check": self._check(response),
            }
        )

    def _labels(self) -> dict[str, str]:
        labels = {}
        for first in self.factors:
            labels[f"{first}²"] = f"{first} (courbure)"
            for second in self.factors:
                labels[f"{first}:{second}"] = f"{first} × {second}"
        return labels

    def _anova(self, response: str) -> dict[str, Any]:
        result = self.models[response]
        labels = self._labels()
        visible = self.conclusions[response].demonstrated
        if result.has_curved_scale and visible is not None:
            # Le tableau est calculé sur l'échelle du modèle : ses verdicts aussi.
            visible = _visible_terms(result)
        p_values = _term_p_values(result)
        keys = {self._term_source(term): term for term in result.terms}
        table = result.anova
        total = float(table["Somme_carres"].sum(skipna=False))
        rows = []
        for _, row in table.iterrows():
            source = str(row["Source"])
            term = keys.get(source)
            p = float(row["p"]) if pd.notna(row["p"]) else None
            verdict = ""
            if term is not None and visible is not None:
                if term in visible:
                    verdict = "Effet prouvé"
                elif p_values.get(term, 1.0) <= ALPHA:
                    verdict = "Piste à confirmer"
                else:
                    verdict = "Rien de prouvé"
            elif "ourbure" in source and term is None and p is not None:
                verdict = "Réponse courbe" if p <= ALPHA else "Pas de courbure visible"
            rows.append(
                {
                    "source": labels.get(source, source),
                    "ss": float(row["Somme_carres"]),
                    "df": float(row["DDL"]),
                    "ms": float(row["Carre_moyen"]) if pd.notna(row["Carre_moyen"]) else None,
                    "f": float(row["F"]) if pd.notna(row["F"]) else None,
                    "p": p,
                    "share": float(row["Somme_carres"]) / total if total > 0 else None,
                    "verdict": verdict,
                }
            )
        fit = result.fit_statistics
        lack = result.lack_of_fit
        return {
            "rows": rows,
            "lenth": result.lenth is not None,
            "split_plot": result.split_plot is not None,
            "deterministic": bool(result.config.deterministic),
            "r2": fit.get("R2"),
            "r2_adjusted": fit.get("R2_ajuste"),
            "r2_predicted": fit.get("R2_predit"),
            "s": fit.get("Erreur_prevision" if result.config.deterministic else "RMSE"),
            "usual_error": usual_error(result, next(r["unit"] for r in self.study["responses"] if r["name"] == response)),
            "multiplicative": result.has_curved_scale,
            "n": fit.get("N"),
            "lack_of_fit": lack[["Source", "Somme_carres", "DDL", "F", "p"]].to_dict("records"),
            "shared": sum(len(term) > 1 for term in result.terms),
            "alpha": ALPHA,
            "warnings": result.warnings,
            "dropped": result.dropped_terms,
        }

    def _sizes(self, response: str) -> list[dict[str, Any]]:
        """Taille de chaque effet, du plus grand au plus petit."""
        items = sorted(self.conclusions[response].sizes, key=lambda item: -item.size)
        return [
            {
                "factor": item.factor,
                "size": item.size,
                "low": item.low,
                "high": item.high,
                "demonstrated": item.demonstrated,
                "verdict": item.verdict,
            }
            for item in items
        ]

    @staticmethod
    def _term_source(term: tuple[str, ...]) -> str:
        if len(term) == 2 and term[0] == term[1]:
            return f"{term[0]}²"
        return ":".join(term)

    def _coefficients(self, response: str) -> list[dict[str, Any]]:
        labels = self._labels()
        table = self.models[response].coefficients
        return [
            {
                "term": "Constante" if row["Terme"] == "Intercept" else labels.get(row["Terme"], row["Terme"]),
                "value": row["Coefficient"],
                "error": row["Erreur_type"],
                "t": row["t"],
                "p": row["p"],
            }
            for _, row in table.iterrows()
        ]

    def _interactions(self, response: str) -> list[dict[str, Any]]:
        if len(self.factors) < 2:
            return []
        demonstrated = self.conclusions[response].demonstrated or set()
        units = {factor["name"]: factor["unit"] for factor in self.study["factors"]}
        pairs = []
        for answer in analyze_interactions(self.models[response]):
            status, message = answer.status, answer.message
            if status == CLEAR and (answer.first, answer.second) not in demonstrated:
                status = "Piste à confirmer"
                message = (
                    f"{answer.first} et {answer.second} semblent interagir, mais un tel écart peut venir "
                    "du hasard quand on teste plusieurs paires. Des essais de plus le diraient."
                )
            lines = []
            if answer.lines is not None:
                for level, part in answer.lines.groupby(answer.second, sort=False):
                    lines.append(
                        {"level": level, "x": part[answer.first].tolist(), "y": part["Prevision"].tolist()}
                    )
            pairs.append(
                {
                    "first": answer.first,
                    "second": answer.second,
                    "first_unit": units[answer.first],
                    "second_unit": units[answer.second],
                    "status": status,
                    "p": answer.p,
                    "message": message,
                    "lines": lines,
                }
            )
        order = [CLEAR, "Piste à confirmer"]
        return sorted(pairs, key=lambda pair: order.index(pair["status"]) if pair["status"] in order else 2)

    def _check(self, response: str) -> dict[str, Any]:
        result, diagnostic = self.models[response], self.diagnostics[response]
        fitted = inverse_transform(result.model.fittedvalues, result.transform)
        observed = inverse_transform(result.model.model.endog, result.transform)
        available = diagnostic.available
        return {
            "observed": _figure(observed_vs_predicted(result)),
            "residuals": _figure(residuals_four_in_one(result, diagnostic), keep_titles=True)
            if available
            else None,
            "tests": diagnostic.tests.to_dict("records"),
            "messages": diagnostic.messages,
            "runs": [
                {"run": int(run), "observed": seen, "predicted": guess, "gap": _tidy(seen - guess, seen)}
                for run, seen, guess in zip(result.clean_original["RunOrder"], observed, fitted)
            ],
        }

    def _assess(self, measured: list[float], expected: dict[str, Any]) -> Any:
        return assess_confirmation(
            measured,
            predicted_mean=expected["mean"],
            prediction_low=expected["low"],
            prediction_high=expected["high"],
            deterministic=bool(self.study["needs"]["simulation"]),
        )

    # Prédiction et réglage ---------------------------------------------------------------

    def _clean_settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        cleaned = {}
        for factor in self.study["factors"]:
            name = factor["name"]
            if name not in settings:
                raise UserError(f"« {name} » : choisissez un réglage.")
            if factor["kind"] == "categorical":
                if settings[name] not in factor["levels"]:
                    raise UserError(f"« {name} » : ce choix n'existe pas.")
                cleaned[name] = settings[name]
                continue
            value = number(settings[name], name)
            if not factor["low"] - 1e-9 <= value <= factor["high"] + 1e-9:
                raise UserError(
                    f"« {name} » : restez entre {french(factor['low'])} et {french(factor['high'])}. "
                    "Le modèle ne sait rien en dehors des plages essayées."
                )
            cleaned[name] = value
        return cleaned

    def predict(self, settings: dict[str, Any], future_n: int = 1) -> list[dict[str, Any]]:
        frame = pd.DataFrame([self._clean_settings(settings)])
        answers = []
        for response in self.study["responses"]:
            name = response["name"]
            row = self.models[name].predict_physical(frame, ALPHA, future_n).iloc[0]
            low, high = float(row["obs_ci_lower"]), float(row["obs_ci_upper"])
            if self.models[name].config.deterministic:
                low, high = (float(bound[0]) for bound in self.models[name].likely_range([row["mean"]]))
            answers.append(
                plain(
                    {
                        "response": name,
                        "unit": response["unit"],
                        "digits": distinct_digits(low, high, self.digits(name)),
                        "doubt": self.doubt(name, frame),
                        "mean": float(row["mean"]),
                        "low": low,
                        "high": high,
                        "mean_low": float(row["mean_ci_lower"]),
                        "mean_high": float(row["mean_ci_upper"]),
                        "status": _status(response, float(row["mean"]), low, high),
                    }
                )
            )
        return answers

    def goals(self, cautious: bool = True) -> list[ResponseGoal]:
        """Traduit les souhaits en objectifs de calcul.

        ``cautious`` garde la marge d'erreur du modèle entre la prévision et chaque limite à respecter.
        """
        goals = []
        for response in self.study["responses"]:
            name = response["name"]
            if response["goal"] == "limit":
                bottom, top = _limits(response)
                goals.append(ResponseGoal(name, "range", bottom, np.nan, top, cautious=cautious))
                continue
            values = self.table[name].to_numpy(dtype=float)
            low, high = float(np.nanmin(values)), float(np.nanmax(values))
            spread = high - low
            if response["goal"] == "target":
                margin, target = response["tolerance"], response["target"]
                goals.append(ResponseGoal(name, "target", target - margin, target, target + margin))
                continue
            limit = response["limit"]
            if response["goal"] == "minimize":
                upper = limit if limit is not None else high + spread
                # Une cible au-delà du mesuré : le calcul cherche toujours mieux que « déjà bon ».
                goals.append(ResponseGoal(name, "minimize", low, min(low, upper) - spread, upper))
            else:
                lower = limit if limit is not None else low - spread
                goals.append(ResponseGoal(name, "maximize", lower, max(high, lower) + spread, high))
        return goals

    def best(self) -> dict[str, Any]:
        """Réglage conseillé, avec ce qu'il faut savoir avant de s'en servir."""
        if self._best is not None:
            return self._best
        goals = self.goals()
        found = optimize_responses(self.models, goals, samples=12000, top_n=1).iloc[0]
        if float(found["Depassement"]) > 0 and any(goal.cautious for goal in goals):
            # Impossible avec toute la marge : on accepte de frôler les limites.
            goals = self.goals(cautious=False)
            found = optimize_responses(self.models, goals, samples=12000, top_n=1).iloc[0]
        reachable = float(found["Depassement"]) <= 0
        found = self._round(found, goals)
        settings, edges = {}, []
        for factor in self.study["factors"]:
            value = found[factor["name"]]
            if factor["kind"] == "categorical":
                settings[factor["name"]] = str(value)
                continue
            low, high, value = factor["low"], factor["high"], float(value)
            settings[factor["name"]] = value
            if min(value - low, high - value) < 0.01 * (high - low):
                edges.append(factor["name"])
        predictions = self.predict(settings)
        reachable = reachable and all(item["status"] != BAD for item in predictions)
        self._best = {
            "settings": settings,
            "edges": edges,
            "reachable": reachable,
            "blocking": [] if reachable else self._blocking(),
            "predictions": predictions,
            "note": float(found["Desirabilite_globale"]) if reachable else 0.0,
            "notes": {
                name: float(found[f"Desirabilite_{name}"]) if reachable else 0.0 for name in self.models
            },
            "trusted": all(self._trusted(name) for name in self.models),
        }
        return self._best

    def _round(self, found: pd.Series, goals: list[ResponseGoal]) -> pd.Series:
        """Arrondit le réglage à ce qu'on sait régler, sans franchir une limite qu'il respectait."""
        choices: dict[str, list[Any]] = {}
        for factor in self.study["factors"]:
            name, low, high = factor["name"], factor["low"], factor["high"]
            if factor["kind"] == "categorical":
                choices[name] = [found[name]]
                continue
            value = float(found[name])
            nearest, step = _round_setting(value, high - low), _setting_step(high - low)
            other = float(np.round(nearest + (step if value > nearest else -step), 10))
            choices[name] = list(dict.fromkeys(min(max(item, low), high) for item in (nearest, other)))
        first = pd.DataFrame([{name: values[0] for name, values in choices.items()}])
        rounded = score_settings(self.models, goals, first).iloc[0]
        if rounded["Depassement"] <= found["Depassement"] or len(choices) > 10:
            return rounded
        every = pd.DataFrame(list(product(*choices.values())), columns=list(choices))
        return score_settings(self.models, goals, every).iloc[0]

    def _blocking(self) -> list[str]:
        """Dit quelle exigence empêche de tout tenir, et où il faudrait élargir."""
        sentences, alone = [], []
        for response in filter(has_limit, self.study["responses"]):
            name, unit = response["name"], response["unit"]
            low, high = _limits(response)
            goal = ResponseGoal(name, "range", low, np.nan, high)
            model = {name: self.models[name]}
            found = optimize_responses(model, [goal], samples=3000, top_n=1).iloc[0]
            if float(found["Depassement"]) <= 0:
                alone.append(name)
                continue
            value = float(found[f"Prediction_{name}"])
            wanted = f"au plus {_shown(high, unit)}" if value > high else f"au moins {_shown(low, unit)}"
            text = (
                f"« {name} » : le mieux possible dans les plages essayées est "
                f"{measure_text(value, self.digits(name))} {unit}".rstrip() + f", et vous demandez {wanted}."
            )
            edges = [
                f"« {factor['name']} »"
                for factor in self.study["factors"]
                if factor["kind"] != "categorical"
                and any(factor["name"] in term for term in self.models[name].terms)
                and min(found[factor["name"]] - factor["low"], factor["high"] - found[factor["name"]])
                < 0.01 * (factor["high"] - factor["low"])
            ]
            if edges:
                text += f" Pour aller plus loin, il faudrait élargir la plage de {_listed(edges)}."
            sentences.append(text)
        if len(alone) > 1 and not sentences:
            sentences.append(
                f"Chaque limite est tenable seule, mais pas toutes ensemble : {_listed([f'« {x} »' for x in alone])} "
                "demandent des réglages opposés."
            )
        return sentences

    def digits(self, response: str) -> int:
        """Décimales utiles pour cette mesure."""
        digits = useful_digits(self.table[response])
        # Une limite de 6 mm demande de distinguer 5,9 de 6,1, même si les essais vont jusqu'à 50 mm.
        wanted = next(item for item in self.study["responses"] if item["name"] == response)
        marks = [abs(mark) for mark in _limits(wanted) if np.isfinite(mark) and mark]
        written = max((len(str(value).partition(".")[2]) for value in self.table[response].dropna()), default=0)
        needed = max((1 - int(np.floor(np.log10(mark))) for mark in marks), default=0)
        return max(digits, min(needed, written))

    def doubt(self, response: str, settings: pd.DataFrame | None = None) -> str:
        """Pourquoi l'écart réel peut dépasser l'intervalle affiché, qui suppose que le modèle est juste."""
        result = self.models[response]
        new = "calcul" if result.config.deterministic else "essai"
        if not self._trusted(response):
            predicted = result.fit_statistics.get("R2_predit", np.nan)
            if np.isfinite(predicted):
                return f"Le modèle prévoit mal un {new} nouveau. L'écart réel peut être bien plus grand."
            return f"Ces {new}s ne permettent pas de vérifier si le modèle sait prévoir."
        if misses_an_effect(result):
            return "Le modèle ne suit pas assez bien les mesures. L'écart réel peut être plus grand que prévu ici."
        if settings is not None and self._below_zero(result, result.predict_physical(settings, ALPHA)).any():
            return (
                "La prévision descend sous zéro, alors que toutes vos mesures sont positives. Si cette mesure "
                "ne peut pas être négative, le modèle se trompe ici."
            )
        # Avec de vrais essais, l'intervalle s'élargit déjà loin du centre.
        if result.config.deterministic and settings is not None and result.beyond_runs(settings).any():
            return "Ce réglage est dans un coin que le plan n'a pas calculé. L'écart réel peut être plus grand que prévu ici."
        return ""

    @staticmethod
    def _below_zero(result: Any, row: pd.DataFrame) -> np.ndarray:
        """Prévisions sous zéro pour une mesure toujours positive, marge comprise en simulation."""
        if not result.always_positive():
            return np.zeros(len(row), dtype=bool)
        # Avec de vrais essais, un large intervalle descend souvent sous zéro sans que le modèle soit faux.
        lowest = prediction_bounds(result, row)[0] if result.config.deterministic else row["mean"].to_numpy()
        return lowest <= 0

    def _trusted(self, response: str) -> bool:
        predicted = self.models[response].fit_statistics.get("R2_predit", np.nan)
        return bool(np.isfinite(predicted) and predicted >= 0.5)

    def surface(
        self, response: str, first: str, second: str, settings: dict[str, Any], kind: str
    ) -> dict[str, Any]:
        """Carte des niveaux ou surface 3D d'une mesure, les autres réglages restant fixes."""
        if response not in self.models:
            raise UserError("Cette mesure n'existe pas dans l'étude.")
        cleaned = self._clean_settings(settings)
        try:
            relief, contour, _ = response_surface(
                self.models[response], first, second, hold_values=cleaned
            )
        except ValueError as error:
            raise UserError(str(error)) from None
        figure = relief if kind == "surface" else contour
        point = pd.DataFrame([cleaned])
        height = float(self.models[response].predict_physical(point)["mean"].iloc[0])
        marker = {"color": "#ff7a1a", "size": 7 if kind == "surface" else 16}
        marker["line"] = {"color": "white", "width": 2}
        common = {"mode": "markers", "marker": marker, "name": "Réglage choisi", "hoverinfo": "name"}
        if kind == "surface":
            figure.add_trace(go.Scatter3d(x=[cleaned[first]], y=[cleaned[second]], z=[height], **common))
        else:
            figure.add_trace(go.Scatter(x=[cleaned[first]], y=[cleaned[second]], **common))
        return _figure(figure)

    def zone(self, first: str, second: str, settings: dict[str, Any], size: int = 41) -> dict[str, Any]:
        """Où toutes les limites sont tenues : 0 hors limite, 1 de justesse, 2 conforme."""
        kinds = {factor["name"]: factor for factor in self.study["factors"]}
        if first == second or any(
            name not in kinds or kinds[name]["kind"] == "categorical" for name in (first, second)
        ):
            raise UserError("Choisissez deux réglages chiffrés différents.")
        cleaned = self._clean_settings(settings)
        x = np.linspace(kinds[first]["low"], kinds[first]["high"], size)
        y = np.linspace(kinds[second]["low"], kinds[second]["high"], size)
        grid_x, grid_y = np.meshgrid(x, y)
        frame = pd.DataFrame({name: [cleaned[name]] * grid_x.size for name in self.factors})
        frame[first], frame[second] = grid_x.ravel(), grid_y.ravel()
        state = np.full(grid_x.size, 2)
        for response in self.study["responses"]:
            if not has_limit(response):
                continue
            model = self.models[response["name"]]
            row = model.predict_physical(frame, ALPHA)
            low, high = _limits(response)
            mean = row["mean"].to_numpy()
            lower, upper = prediction_bounds(model, row)
            inside = (mean >= low) & (mean <= high)
            safe = (lower >= low) & (upper <= high) & ~self._below_zero(model, row)
            state = np.minimum(state, np.where(~inside, 0, np.where(safe, 2, 1)))
        return plain(
            {
                "x": x.tolist(),
                "y": y.tolist(),
                "state": state.reshape(grid_x.shape).tolist(),
                "share": float((state > 0).mean()),
            }
        )

    def confirmations(self, values: dict[str, list[Any]]) -> dict[str, Any]:
        """Essais de confirmation déjà faits au réglage conseillé, pour le rapport."""
        answers = {}
        for response in self.study["responses"]:
            name = response["name"]
            measured = [value for value in values.get(name, []) if value is not None]
            if measured:
                expected = self.predict(self.best()["settings"], len(measured))
                answers[name] = self._assess(measured, next(x for x in expected if x["response"] == name))
        return answers

    def confirm(self, settings: dict[str, Any], values: dict[str, list[Any]]) -> list[dict[str, Any]]:
        """Compare des essais de confirmation à la prévision pour leur moyenne."""
        answers = []
        for response in self.study["responses"]:
            name = response["name"]
            measured = [number(value, name, False) for value in values.get(name, [])]
            measured = [value for value in measured if value is not None]
            size = max(1, len(measured))
            expected = next(item for item in self.predict(settings, size) if item["response"] == name)
            answer = {"response": name, "unit": response["unit"], "count": len(measured), **expected}
            if measured:
                check = self._assess(measured, expected)
                low, high = _limits(response)
                answer |= {
                    "observed": check.observed_mean,
                    "confirmed": check.inside_prediction_interval,
                    "within_limit": bool(low <= check.observed_mean <= high),
                    "message": check.message,
                }
            answers.append(plain(answer))
        return answers


def has_limit(response: dict[str, Any]) -> bool:
    return response["goal"] in {"target", "limit"} or response["limit"] is not None


def within(response: dict[str, Any], value: float) -> bool:
    low, high = _limits(response)
    return bool(low <= value <= high)


def limits_text(response: dict[str, Any], value: Any = french) -> str:
    """L'exigence donnée, en mots. ``value`` écrit un nombre."""
    if response["goal"] == "target":
        return f"{value(response['target'])}, à ± {value(response['tolerance'])}"
    low, high = _limits(response)
    if np.isfinite(low) and np.isfinite(high):
        return f"Entre {value(low)} et {value(high)}"
    return f"Au plus {value(high)}" if np.isfinite(high) else f"Au moins {value(low)}"


def _shown(value: float, unit: str) -> str:
    return f"{french(value)} {unit}".rstrip()


def _listed(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} et {names[-1]}"


def _limits(response: dict[str, Any]) -> tuple[float, float]:
    if response["goal"] == "target":
        return response["target"] - response["tolerance"], response["target"] + response["tolerance"]
    if response["goal"] == "limit":
        low, high = response.get("floor"), response["limit"]
        return -np.inf if low is None else low, np.inf if high is None else high
    if response["limit"] is None:
        return -np.inf, np.inf
    return (-np.inf, response["limit"]) if response["goal"] == "minimize" else (response["limit"], np.inf)


def _status(response: dict[str, Any], mean: float, low: float, high: float) -> str:
    if not has_limit(response):
        return FREE
    bottom, top = _limits(response)
    if not bottom <= mean <= top:
        return BAD
    if np.isfinite(low) and np.isfinite(high):
        return GOOD if low >= bottom and high <= top else NARROW
    return NARROW


def _tidy(gap: float, scale: float) -> float:
    """Un écart dû au seul arrondi du calcul vaut zéro."""
    return 0.0 if abs(gap) < 1e-9 * max(abs(scale), 1e-300) else float(gap)


def _setting_step(spread: float) -> float:
    return float(10.0 ** np.floor(np.log10(spread / 50)))


def _round_setting(value: float, spread: float) -> float:
    """Arrondit au centième de la plage : on ne règle pas une machine à 43,2871 bar."""
    step = _setting_step(spread)
    return float(np.round(np.round(value / step) * step, 10))


# Couleurs du moteur, puis celles du logiciel.
PALETTE = {
    "#1769c2": "#2563d9",
    "#0b4f9c": "#13204a",
    "#ff7900": "#ff7a1a",
    "#b45309": "#96400a",
    "#dc2626": "#d02a3a",
    "#2f9e44": "#0f9d8f",
    "#64748b": "#4a5573",
    "#e5e7eb": "#dfe5f0",
    "#111827": "#131a33",
    "#eff6ff": "#f2f6fd",
    "#f8fafc": "#f2f6fd",
}

RELIEF = [[0.0, "#f2f6fd"], [0.35, "#a9c5f7"], [0.7, "#5b8ff5"], [1.0, "#2563d9"]]
DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")
# Notes du moteur que l'écran dit déjà, sous le graphique ou en tête.
REPEATED = re.compile(r"●|ⓘ|Pente forte|Moyenne globale|Réglage recommandé")


def _figure(
    figure: go.Figure, labels: dict[str, str] | None = None, *, keep_titles: bool = False
) -> dict[str, Any]:
    """Figure du moteur, sans son titre : l'écran a déjà le sien."""
    text = figure.to_json()
    for old, new in PALETTE.items():
        text = text.replace(old, new).replace(old.upper(), new)
    data = json.loads(text)
    layout = data["layout"]
    layout["annotations"] = [
        note for note in layout.get("annotations", []) if not REPEATED.match(str(note.get("text")))
    ]
    for item in layout["annotations"]:
        item["text"] = DECIMAL.sub(",", str(item["text"]))
    for trace in data["data"]:
        if isinstance(trace.get("text"), list):
            trace["text"] = [DECIMAL.sub(",", item) if isinstance(item, str) else item for item in trace["text"]]
        if trace.get("colorscale"):
            trace["colorscale"] = RELIEF
    layout.pop("title", None)
    layout.pop("template", None)
    layout["font"] = {**layout.get("font", {}), "family": "Barlow, Segoe UI, sans-serif", "size": 14}
    layout["paper_bgcolor"] = "rgba(0,0,0,0)"
    margin = layout.setdefault("margin", {})
    margin["t"] = 64 if keep_titles else 34
    layout["separators"] = ", "
    if labels:
        for trace in data["data"]:
            if isinstance(trace.get("y"), list):
                trace["y"] = [labels.get(item, item) for item in trace["y"]]
    return data
