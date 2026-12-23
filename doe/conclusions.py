"""Conclusions en français, écrites par des règles à partir des seuls résultats calculés."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy import stats

from .diagnostics import DiagnosticResult, compute_diagnostics
from .formatting import gap_unit
from .interactions import (
    CLEAR,
    UNKNOWN,
    InteractionPair,
    analyze_interactions,
    mains_mixed_with_pairs,
)
from .modeling import DOEModelResult, Term, _plain_term, _term_p_values, fit_doe_model
from .usefulness import (
    EXCLUDED,
    LIKELY_SMALL,
    LIKELY_USEFUL,
    OPEN,
    TOO_SMALL,
    EffectSize,
    effect_size,
    judge,
    middle_settings,
)

RELIABLE = "Fiable"
CAREFUL = "À prendre avec prudence"
UNUSABLE = "Pas de conclusion possible"


@dataclass(slots=True)
class Conclusion:
    """Ce que l'utilisateur doit retenir, dans l'ordre de lecture."""

    confidence: str
    confidence_reasons: list[str]
    findings: list[str]
    not_seen: list[str]
    interactions: list[str]
    next_step: str
    ranking: list[str] = field(default_factory=list)
    simplified: DOEModelResult | None = None
    # Termes démontrés, ou ``None`` si les essais ne permettent pas d'en juger.
    demonstrated: set[Term] | None = None
    # Taille de chaque effet, comparée à l'écart qui compte s'il est donné.
    sizes: list[EffectSize] = field(default_factory=list)
    useful: float | None = None
    # Ce qu'on peut dire des réglages sans effet démontré.
    unseen: list[str] = field(default_factory=list)

    def sentences(self) -> list[str]:
        return [*self.findings, *self.interactions, *self.unseen]


def french_number(value: float, digits: int = 3) -> str:
    if value != 0 and (abs(value) >= 10**digits or abs(value) < 1e-3):
        text = f"{value:.0f}" if abs(value) >= 1 else f"{value:.1e}"
    else:
        text = f"{value:.{digits}g}"
    return text.replace(".", ",").replace("-", "−")


def _with_unit(text: str, unit: str) -> str:
    return f"{text} {unit}".strip()


def _visible_terms(result: DOEModelResult) -> set[Term] | None:
    """Termes démontrés, ou ``None`` si les essais ne permettent pas d'en juger."""
    if result.config.deterministic:
        error = result.fit_statistics["Erreur_modele"]
        if not np.isfinite(error):
            return None
        effects = result.coefficients.set_index("Terme")["Effet_2xCoef"].abs()
        return {
            term
            for term in result.terms
            if effects[[n for n in effects.index if _same_term(n, term)]].max() > 2 * error
        }
    if result.lenth is not None:
        strict = set(result.lenth.effects.query("Tres_probable")["Terme"])
        return {
            term
            for term in result.terms
            if result.lenth.is_significant(":".join(_plain_term(term)))
            and (len(term) == 1 or ":".join(_plain_term(term)) in strict)
        }
    if not result.fit_statistics["Tests_valides"]:
        return None
    # Un plan teste souvent dix interactions à la fois : au même seuil, le hasard en montrerait une
    # presque une fois sur deux. On partage donc le risque entre elles.
    alpha = result.config.alpha
    shared = alpha / max(1, sum(len(term) > 1 for term in result.terms))
    return {
        term
        for term, p in _term_p_values(result).items()
        if p <= (alpha if len(term) == 1 else shared)
    }


def _same_term(label: str, term: Term) -> bool:
    """Compare ``Matière[PP]:A`` au terme (Matière, A), sans tenir compte du niveau."""
    pieces = [piece.split("[")[0] for piece in label.split(":")]
    return pieces == _plain_term(term)


def _mean_change(result: DOEModelResult, factor: str) -> tuple[float, object, object]:
    """Écart de réponse quand un facteur traverse sa plage, les autres restant au milieu."""
    middle = middle_settings(result, factor)
    if factor in result.categorical_factors:
        levels = sorted(result.clean_original[factor].unique().tolist(), key=str)
    else:
        levels = [float(value) for value in result.physical_domain(factor)]
    frame = pd.DataFrame([{**row, factor: level} for level in levels for row in middle])
    means = result.predict_physical(frame)["mean"].to_numpy().reshape(len(levels), -1).mean(axis=1)
    if factor in result.categorical_factors:
        first, last = int(means.argmin()), int(means.argmax())
        return float(means[last] - means[first]), levels[first], levels[last]
    return float(means[-1] - means[0]), levels[0], levels[-1]


def _factor_of_change(result: DOEModelResult, factor: str) -> float:
    """Rapport des moyennes aux deux bouts de la plage, si le réglage multiplie la réponse. Sinon 1."""
    if result.transform != "log":
        return 1.0
    ends = [float(value) for value in result.physical_domain(factor)]
    frame = pd.DataFrame([{**row, factor: end} for end in ends for row in middle_settings(result, factor)])
    means = result.predict_physical(frame)["mean"].to_numpy().reshape(2, -1).mean(axis=1)
    return float(means.max() / means.min())


def usual_error(result: DOEModelResult, unit: str = "") -> str:
    """Erreur habituelle du modèle sur un essai qu'on lui cache, en mots. Vide si elle est inconnue."""
    error = result.fit_statistics["Erreur_prevision"]
    if not np.isfinite(error) or not result.fit_statistics["R2_predit"] > 0:
        return ""
    if result.transform == "log":
        share = 100 * float(np.expm1(result.fit_statistics["Erreur_modele"]))
        size = f"d'environ {french_number(share, 2)} % de la valeur" if share >= 1 else "de moins de 1 % de la valeur"
    else:
        size = f"d'environ {_with_unit(french_number(error, 2), gap_unit(unit))}"
    return f"Sur un {'calcul' if result.config.deterministic else 'essai'} qu'on lui cache, son erreur habituelle est {size}."


def _describe(
    result: DOEModelResult,
    factor: str,
    visible: set[Term],
    unit: str,
    factor_unit: str,
    strongest: float,
    judged: EffectSize,
    useful: float | None,
) -> str:
    change, start, end = _mean_change(result, factor)
    # Un effet démontré peut rester négligeable en atelier : on le dit.
    counts = "compte" if useful or abs(change) >= 0.15 * strongest else "a un effet faible"
    remark = ""
    if useful:
        limit = _with_unit(french_number(useful), gap_unit(unit))
        largest = _with_unit(french_number(judged.high), gap_unit(unit))
        if judged.verdict == TOO_SMALL:
            counts = "a un effet réel, mais trop faible pour compter"
            remark = f" Au plus {largest}, sous votre seuil de {limit}."
        elif judged.verdict == LIKELY_SMALL:
            counts = "a un effet réel, sans doute trop faible pour compter"
            remark = f" Votre seuil est de {limit}."
            if np.isfinite(judged.high):
                remark += f" L'effet pourrait atteindre {largest}."
        elif judged.verdict == LIKELY_USEFUL and np.isfinite(judged.low):
            remark = f" Avec l'incertitude, l'effet peut aussi être sous votre seuil de {limit}."
    size = _with_unit(french_number(abs(change)), gap_unit(unit))
    if factor in result.categorical_factors:
        return f"{factor} {counts} : {result.response} est plus élevé de {size} avec {end} qu'avec {start}.{remark}"
    move = f"de {french_number(start, 4)} à {_with_unit(french_number(end, 4), factor_unit)}"
    curved = (factor, factor) in visible
    crossed = any(factor in term and len(set(term)) > 1 for term in visible)
    if (factor,) not in visible and (curved or crossed):
        small = judged.verdict in {TOO_SMALL, LIKELY_SMALL}
        text = f"{factor} {counts}" + (" : " if small else ", mais pas de façon régulière : ")
        reason = "la réponse suit une courbe sur sa plage." if curved else "son effet dépend d'un autre réglage."
        return text + reason + remark
    verb = "augmente" if change > 0 else "diminue"
    text = f"{factor} {counts} : passer {move} {verb} {result.response} de {size} en moyenne"
    ratio = _factor_of_change(result, factor)
    if ratio >= 1.5:
        text += f", soit {'multiplié' if change > 0 else 'divisé'} par {french_number(ratio, 2)}"
    if curved:
        text += ", en suivant une courbe"
    return text + "." + remark


def _unseen(
    names: list[str], sizes: dict[str, EffectSize], unit: str, useful: float | None
) -> list[str]:
    """Une absence d'effet visible n'est pas une preuve, sauf si l'incertitude reste sous le seuil."""
    if not names:
        return []
    if not useful:
        return [f"Aucun effet visible pour : {', '.join(names)}. Cela ne prouve pas qu'il n'y en a aucun."]
    limit = _with_unit(french_number(useful), gap_unit(unit))
    excluded = [name for name in names if sizes[name].verdict == EXCLUDED]
    unsure = [
        f"{name} (jusqu'à {_with_unit(french_number(sizes[name].high), gap_unit(unit))})"
        if np.isfinite(sizes[name].high) and sizes[name].high >= useful
        else name
        for name in names
        if name not in excluded
    ]
    sentences = []
    if excluded:
        sentences.append(
            f"Aucun effet utile pour : {', '.join(excluded)}. En moyenne, il reste sous votre seuil de {limit}."
        )
    if unsure:
        sentences.append(
            f"Aucun effet visible pour : {', '.join(unsure)}. Un effet au-dessus de votre seuil de {limit} "
            "n'est pas exclu."
        )
    return sentences


def conclude(
    result: DOEModelResult,
    diagnostic: DiagnosticResult,
    *,
    unit: str = "",
    interactions: list[InteractionPair] | None = None,
    useful: float | None = None,
) -> Conclusion:
    """Résume une analyse : ce qui compte, la confiance à lui accorder et l'étape suivante.

    ``useful`` est le plus petit écart qui compte pour l'utilisateur, dans l'unité de la réponse.
    Il ne change jamais ce qui est démontré, seulement ce qui mérite qu'on s'en occupe.
    """
    if useful is not None and not (np.isfinite(useful) and useful > 0):
        raise ValueError("L'écart qui compte doit être un nombre plus grand que 0.")
    if result.config.mixture_factors:
        raise ValueError("Les conclusions automatiques ne couvrent pas encore les mélanges.")
    if interactions is None:
        interactions = analyze_interactions(result) if len(result.factors) > 1 else []
    visible = _visible_terms(result)
    if not visible and result.config.deterministic and (main := _dominant(result)):
        return _only_dominant(result, main, visible)
    if visible is None:
        return Conclusion(
            UNUSABLE,
            [
                (
                    "Il y a autant d'inconnues que de calculs : rien ne permet de vérifier le modèle."
                    if result.model.df_resid < 1
                    else "Trop de calculs sont seuls de leur genre : les autres ne permettent pas de les "
                    "prévoir, donc le modèle ne peut pas être vérifié."
                )
                if result.config.deterministic
                else "Il y a autant d'inconnues que d'essais : rien ne permet de séparer un effet du hasard."
            ],
            [],
            [],
            [],
            "Ajoutez des calculs à d'autres réglages : relancer les mêmes n'apprendrait rien."
            if result.config.deterministic
            else "Refaites les mêmes essais une seconde fois, dans un nouvel ordre tiré au sort.",
        )

    # Une paire remise dans le modèle compte aussi si elle est démontrée, jamais si elle est confondue.
    unclear = {(a.first, a.second) for a in interactions if a.status == UNKNOWN}
    visible = {term for term in visible if term not in unclear}
    tested = max(1, len(interactions) - len(unclear))
    visible |= {
        (a.first, a.second)
        for a in interactions
        # Un calcul n'a pas de hasard : une interaction plus grande que l'erreur du modèle suffit.
        if a.status == CLEAR and (result.config.deterministic or a.p <= result.config.alpha / tested)
    }
    active = [factor for factor in result.factors if any(factor in term for term in visible)]
    active.sort(key=lambda factor: -abs(_mean_change(result, factor)[0]))
    strongest = max((abs(_mean_change(result, factor)[0]) for factor in active), default=0.0)
    curved, mixed = _is_curved(result), mains_mixed_with_pairs(result)
    sizes = {factor: effect_size(result, factor, visible) for factor in result.factors}
    if useful:
        for size in sizes.values():
            # Une interaction confondue ou une courbe absente du modèle peut cacher un effet.
            size.verdict = judge(size, useful, can_exclude=not (curved or mixed))
    findings = [
        _describe(
            result,
            factor,
            visible,
            unit,
            str(result.factor_metadata.get(factor, {}).get("unit") or ""),
            strongest,
            sizes[factor],
            useful,
        )
        for factor in active
    ]
    clear, hinted = [], set()
    for answer in interactions:
        pair = (answer.first, answer.second)
        if answer.status == CLEAR and pair in visible:
            clear.append(answer.message)
        elif answer.status == CLEAR:
            hinted.update(pair)
            clear.append(f"Piste à confirmer : {answer.first} et {answer.second} semblent interagir.")
    # Un facteur retiré du modèle, car confondu avec d'autres, n'a jamais été jugé.
    unknown = [name for name in result.factors if name in result.dropped_terms and name not in active]
    not_seen = [
        name for name in result.factors if name not in active and name not in hinted and name not in unknown
    ]

    simplified = _simplified(result, visible)
    outliers = _outliers(result, diagnostic)
    holds = _holds_without(result, outliers, visible) if outliers else False
    reasons, stop = _doubts(result, outliers, bool(active), simplified is not None)
    if outliers:
        reasons.insert(1, _without_outliers(outliers, holds, bool(active)))
    if active and mixed:
        reasons.append(
            "Ce plan suppose que les facteurs n'interagissent pas : une forte interaction peut imiter "
            "l'effet d'un réglage."
        )
    if useful and not active and not hinted and not unknown and not outliers and all(
        size.verdict == EXCLUDED for size in sizes.values()
    ):
        limit = _with_unit(french_number(useful), gap_unit(unit))
        return Conclusion(
            RELIABLE,
            [
                f"Le modèle est assez précis pour voir un effet de {limit}, et il n'y en a pas."
                if result.config.deterministic
                else f"Les essais sont assez précis pour voir un effet de {limit}, et il n'y en a pas."
            ],
            [f"Aucun réglage ne change {result.response} d'au moins {limit} en moyenne dans les plages essayées."],
            [],
            [],
            "Gardez les réglages les moins chers ou les plus rapides, ou élargissez les plages.",
            demonstrated=visible,
            sizes=list(sizes.values()),
            useful=useful,
        )
    if stop:
        confidence = UNUSABLE
    elif reasons:
        confidence = CAREFUL
    else:
        confidence = RELIABLE
        runs = "calculs" if result.config.deterministic else "essais"
        reasons = [f"Le modèle décrit bien les {runs} et prévoit correctement ceux qu'on lui cache."]
    unseen_hard = [name for name in result.config.hard_factors if name in not_seen]
    if active and unseen_hard and result.split_plot is not None:
        reasons.append(_hard_precision(result, unseen_hard))
    if not active:
        done = "calculs réalisés" if result.config.deterministic else "essais réalisés"
        findings = [f"Aucun réglage n'a d'effet démontré sur les {done}.", *_leading(result)]
    next_step = _next_step(
        result, active, bool(unclear), curved, stop, simplified is None, bool(outliers) and not holds
    )
    unseen = _unseen(not_seen, sizes, unit, useful) if active or useful else []
    if unknown:
        unseen.append(
            f"Impossible à juger avec ce plan : {', '.join(unknown)}. Son effet est confondu avec d'autres."
            if len(unknown) == 1
            else f"Impossibles à juger avec ce plan : {', '.join(unknown)}. Leurs effets sont confondus avec d'autres."
        )
    if active and not outliers and all(
        sizes[name].verdict in {TOO_SMALL, LIKELY_SMALL} for name in active
    ) and not any(sizes[name].verdict == OPEN for name in not_seen):
        next_step = (
            "Aucun effet démontré n'atteint votre seuil : choisissez surtout les réglages les moins chers "
            "ou les plus rapides, puis "
            + ("vérifiez par un calcul." if result.config.deterministic else "confirmez par trois essais.")
        )
    return Conclusion(
        confidence,
        reasons,
        findings,
        not_seen if active else [],
        clear,
        next_step,
        active,
        simplified,
        visible,
        list(sizes.values()),
        useful,
        unseen,
    )


def _dominant(result: DOEModelResult) -> tuple[str, float] | None:
    """Le réglage qui suit à lui seul au moins la moitié des écarts entre calculs, avec cette part."""
    values = result.clean_original[result.response].to_numpy(dtype=float)
    total = float(np.sum((values - values.mean()) ** 2))
    shares = {}
    for factor in result.factors:
        column = result.clean_original[factor]
        if factor in result.categorical_factors:
            columns = pd.get_dummies(column).to_numpy(dtype=float)
        else:
            x = column.to_numpy(dtype=float)
            x = (x - x.mean()) / (float(np.ptp(x)) or 1.0)
            columns = np.column_stack([x**power for power in range(min(3, column.nunique()))])
        freedom = len(values) - np.linalg.matrix_rank(columns)
        if freedom < 2 or total <= 0:
            continue
        gaps = values - columns @ np.linalg.lstsq(columns, values, rcond=None)[0]
        # Part ajustée : une courbe passe toujours un peu mieux par quelques points.
        shares[factor] = 1 - float(gaps @ gaps) / freedom / (total / (len(values) - 1))
    if not shares:
        return None
    first = max(shares, key=shares.get)
    return (first, shares[first]) if shares[first] >= 0.5 else None


def _only_dominant(result: DOEModelResult, main: tuple[str, float], visible: set[Term] | None) -> Conclusion:
    """Une simulation dont le modèle n'est pas vérifiable dit tout de même quel réglage domine."""
    factor, share = main
    others = [name for name in result.factors if name != factor]
    return Conclusion(
        CAREFUL,
        [
            "Le modèle complet n'est pas assez sûr avec ces calculs : il a trop de termes, ou il est trop simple. "
            "Seul le réglage qui domine se dégage.",
            *_different_twins(result),
        ],
        [
            f"{factor} semble dominer : ce réglage suit à lui seul environ {100 * share:.0f} % des écarts entre "
            "calculs. C'est une piste solide, pas encore une prévision."
        ],
        [],
        [],
        f"Ajoutez des calculs à d'autres valeurs de {factor}, puis relancez l'analyse. Relancer les mêmes calculs "
        "n'apprendrait rien.",
        demonstrated=visible,
        unseen=[f"Rien de sûr pour : {', '.join(others)}."] if others else [],
    )


def _different_twins(result: DOEModelResult) -> list[str]:
    """Deux calculs aux mêmes réglages doivent donner la même valeur."""
    if not result.config.deterministic:
        return []
    data = result.clean_original
    groups = data.groupby(result.factors, sort=False)[result.response]
    gap = float((groups.max() - groups.min()).max())
    if gap <= 0.005 * float(np.ptp(data[result.response].to_numpy(dtype=float))):
        return []
    return [
        "Des calculs aux mêmes réglages donnent des valeurs différentes : le maillage a changé, ou un réglage "
        "manque dans l'étude."
    ]


def _error_freedom(result: DOEModelResult) -> float:
    """Ce qu'il reste d'essais pour mesurer le hasard."""
    if result.lenth is not None:
        return float(result.lenth.degrees_of_freedom)
    return float((result.error_model or result.model).df_resid)


def _leading(result: DOEModelResult) -> list[str]:
    """Le terme qui ressort le plus sans être démontré, s'il se distingue un peu du hasard."""
    if result.config.deterministic:
        return []
    if result.lenth is not None:
        table = result.lenth.effects
        row = table.loc[table["Effet"].abs().idxmax()]
        terms = [term for term in result.terms if ":".join(_plain_term(term)) == row["Terme"]]
        ratio = abs(row["Effet"]) / result.lenth.pseudo_error if result.lenth.pseudo_error > 0 else 0.0
        p_values = {term: 2 * stats.t.sf(ratio, result.lenth.degrees_of_freedom) for term in terms}
    else:
        p_values = {term: p for term, p in _term_p_values(result).items() if np.isfinite(p)}
    if not p_values:
        return []
    term = min(p_values, key=p_values.get)
    if p_values[term] > 0.2:
        return []
    if len(term) == 1:
        name = term[0]
    elif len(set(term)) == 1:
        name = f"la courbure de {term[0]}"
    else:
        name = f"l'interaction entre {term[0]} et {term[1]}"
    p, alpha = p_values[term], result.config.alpha
    # Trois décimales : une valeur juste au-dessus du seuil ne doit pas sembler égale à lui.
    shown = f"p = {p:.3f}".replace(".", ",") if p >= 0.001 else "p < 0,001"
    several = sum(len(item) > 1 for item in result.terms)
    if p <= alpha and len(term) > 1 and several > 1:
        shown += (
            f". Le seuil est plus sévère, {french_number(alpha / several, 2)}, car {several} interactions ou "
            "courbures sont testées à la fois"
        )
    return [
        f"Ce qui ressort le plus est {name}, mais ce n'est pas démontré ({shown}). C'est une piste, pas un résultat."
    ]


def _holds_without(result: DOEModelResult, outliers: list[str], visible: set[Term]) -> bool:
    """Vrai si l'analyse sans les essais douteux retient les mêmes réglages."""
    data = result.clean_original
    labels = data["RunOrder"] if "RunOrder" in data else pd.Series(np.arange(1, len(data) + 1))
    try:
        other = fit_doe_model(
            data[~labels.astype(int).astype(str).isin(outliers).to_numpy()],
            response=result.response,
            factors=result.factors,
            categorical_factors=result.categorical_factors,
            config=result.config,
            model_units=result.model_units,
            factor_metadata=result.factor_metadata,
        )
        found = _visible_terms(other)
    except ValueError:
        return False
    before = {name for term in _visible_terms(result) or visible for name in term}
    return found is not None and before == {name for term in found for name in term}


def _without_outliers(outliers: list[str], holds: bool, any_effect: bool) -> str:
    who, which = ("cet essai", "cette mesure") if len(outliers) == 1 else ("ces essais", "ces mesures")
    if holds and not any_effect:
        return f"Sans {who}, aucun réglage ne ressort non plus."
    if holds:
        return f"Sans {who}, les mêmes réglages ressortent : la conclusion ne dépend pas de {which}."
    return f"Sans {who}, les réglages retenus ne seraient pas les mêmes : vérifiez d'abord {which}."


def _hard_precision(result: DOEModelResult, names: list[str]) -> str:
    """Rappelle qu'un facteur difficile à changer est jugé sur peu de réglages."""
    count = result.clean_original[result.config.whole_plot_column].nunique()
    listed = ", ".join(names)
    return (
        f"{listed} : seulement {count} réglages ont été refaits, donc seul un gros effet se verrait."
    )


def _refit(result: DOEModelResult, terms: list[Term]) -> DOEModelResult:
    return fit_doe_model(
        result.clean_original,
        response=result.response,
        factors=result.factors,
        categorical_factors=result.categorical_factors,
        config=replace(result.config, terms=terms),
        model_units=result.model_units,
        factor_metadata=result.factor_metadata,
    )


def _simplified(result: DOEModelResult, visible: set[Term]) -> DOEModelResult | None:
    """Modèle limité aux effets démontrés, s'il prévoit mieux que le modèle complet."""
    mains = {(name,) for term in visible for name in term}
    kept = [*mains, *(term for term in visible if len(term) > 1)]
    if not visible or len(kept) >= len(result.terms):
        return None
    smaller = _refit(result, kept)
    if result.config.deterministic and result.fit_statistics["R2_predit"] > 0.999:
        # Le modèle retrouve déjà les calculs : le simplifier ne changerait rien d'utile.
        return None
    before, after = (item.fit_statistics["R2_predit"] for item in (result, smaller))
    return smaller if np.isfinite(after) and after > 0 and not after <= before else None


def _is_curved(result: DOEModelResult) -> bool:
    curvature = result.curvature
    return bool(curvature.get("available") and curvature.get("p", 1.0) <= result.config.alpha)


def _doubts(
    result: DOEModelResult, outliers: list[str], any_effect: bool, simpler: bool
) -> tuple[list[str], bool]:
    statistics = result.fit_statistics
    predicted, adjusted = statistics["R2_predit"], statistics["R2_ajuste"]
    reasons = _different_twins(result)
    simulated = result.config.deterministic
    if len(outliers) == 1:
        reasons.append(f"L'essai {outliers[0]} s'écarte nettement des autres : vérifiez sa mesure.")
    elif outliers:
        listed = ", ".join(outliers)
        reasons.append(f"Les essais {listed} s'écartent nettement des autres : vérifiez leurs mesures.")
    if not any_effect and simulated:
        reasons.append("Les écarts entre calculs ne dépassent pas l'erreur du modèle.")
        return reasons, True
    if not any_effect:
        reasons.append(
            "Trop peu d'essais pour trancher : il en reste à peine pour mesurer le hasard, donc même un "
            "grand effet pourrait passer inaperçu."
            if _error_freedom(result) <= 3
            else "Les écarts mesurés restent dans la variation normale des mesures."
        )
        return reasons, True
    if result.lenth is not None:
        reasons.append("Sans essai répété, l'erreur est seulement estimée à partir des petits effets.")
    if np.isfinite(predicted) and simpler and (predicted < 0 or adjusted - predicted > 0.2):
        reasons.append(
            "Le modèle contient trop de termes pour bien prévoir. Limité aux effets démontrés, il "
            "prévoit mieux : utilisez cette version pour chercher un réglage."
        )
    elif np.isfinite(predicted) and predicted < 0:
        reasons.append("Le modèle prévoit moins bien que la simple moyenne : n'utilisez pas ses prévisions.")
    elif np.isfinite(predicted) and adjusted - predicted > 0.2:
        reasons.append(
            f"Le modèle colle aux {'calculs' if simulated else 'essais'} mais prévoit nettement moins bien."
        )
    elif np.isfinite(predicted) and predicted < 0.5:
        reasons.append(
            f"Le modèle prévoit moins de la moitié des écarts d'un {'calcul' if simulated else 'essai'} "
            "nouveau : les effets sont réels, "
            "mais les prévisions restent imprécises."
        )
    elif not np.isfinite(predicted) and result.lenth is None:
        runs = "calculs" if simulated else "essais"
        reasons.append(f"Ces {runs} ne permettent pas de vérifier si le modèle sait prévoir.")
    if simulated and result.predicts_below_zero():
        reasons.append(
            "Le modèle prévoit des valeurs négatives à certains réglages, alors que tous vos calculs donnent "
            "des valeurs positives."
        )
    if _is_curved(result):
        reasons.append("La réponse est courbe entre les extrêmes : le modèle se trompe au milieu des plages.")
    if misses_an_effect(result):
        reasons.append("Il manque un effet dans le modèle : il ne suit pas assez bien les mesures.")
    return reasons, False


def misses_an_effect(result: DOEModelResult) -> bool:
    """Le manque d'ajustement est démontré : le modèle s'écarte des mesures plus que leur dispersion."""
    table = result.lack_of_fit
    lack = table.loc[table["Source"] == "Manque d'ajustement", "p"].dropna()
    return bool(not lack.empty and lack.iloc[0] <= result.config.alpha)


def _far_from_model(result: DOEModelResult, diagnostic: DiagnosticResult) -> list[str]:
    """Essais aberrants, en tenant compte du nombre d'essais examinés (test de Bonferroni)."""
    freedom = float((result.error_model or result.model).df_resid)
    if not diagnostic.available or freedom < 3 or result.config.deterministic:
        return []
    size = np.abs(diagnostic.influence["Residu_standardise"].to_numpy(dtype=float))
    # Résidu de chaque essai, comparé au modèle ajusté sans lui.
    remaining = np.maximum(freedom - size**2, 1e-12)
    ratio = size * np.sqrt((freedom - 1) / remaining)
    p_values = 2 * stats.t.sf(ratio, freedom - 1) * len(size)
    data = result.clean_original
    labels = data["RunOrder"] if "RunOrder" in data else diagnostic.influence["Observation"]
    return [f"{int(label)}" for label, p in zip(labels, p_values) if p < 0.05]


def _outliers(result: DOEModelResult, diagnostic: DiagnosticResult) -> list[str]:
    found = _far_from_model(result, diagnostic)
    pairs = [term for term in result.terms if len(term) > 1]
    if found or not pairs or any(len(set(term)) < len(term) for term in pairs):
        return found
    # Une seule mesure fausse se répartit sur toutes les interactions et s'y cache :
    # on la cherche aussi avec les seuls effets principaux.
    smaller = _refit(result, [term for term in result.terms if len(term) == 1])
    return _far_from_model(smaller, compute_diagnostics(smaller, alpha=smaller.config.alpha))


def _next_step(
    result: DOEModelResult,
    active: list[str],
    unclear: bool,
    curved: bool,
    stop: bool,
    only_model: bool,
    wrong_value: bool,
) -> str:
    if wrong_value:
        return (
            "Vérifiez d'abord la mesure signalée, ou refaites cet essai, puis relancez l'analyse. "
            "Une seule valeur fausse peut cacher les vrais effets."
        )
    predicted = result.fit_statistics["R2_predit"]
    if not stop and only_model and np.isfinite(predicted) and predicted < 0:
        if result.config.deterministic:
            return "Ajoutez des calculs entre les réglages déjà essayés, ou resserrez les plages : le modèle est trop simple."
        return "Répétez les essais pour vérifier ces effets avant de chercher un réglage."
    if stop and result.config.deterministic:
        return (
            "Élargissez les plages, ou vérifiez que chaque réglage est bien transmis au calcul. Relancer les "
            "mêmes calculs n'apprendrait rien. Un maillage plus fin peut aussi révéler un effet."
        )
    if stop and _error_freedom(result) <= 3:
        return "Répétez les essais du plan, dans un nouvel ordre tiré au sort : c'est ce qui manque pour trancher."
    if stop:
        return (
            "Élargissez les plages si la machine le permet, ou répétez les essais. Vérifiez aussi que la "
            "mesure est assez précise."
        )
    names = ", ".join(active)
    if curved:
        return f"Complétez l'étude par un plan composite sur : {names}. Il localisera le meilleur réglage."
    if unclear and len(active) > 1:
        return f"Lancez un second plan, plus petit, sur : {names}. Il dira si ces réglages interagissent."
    if result.config.deterministic:
        return "Cherchez le meilleur réglage, puis vérifiez-le en lançant le calcul à ce réglage."
    return "Cherchez le meilleur réglage, puis confirmez-le par trois essais."
