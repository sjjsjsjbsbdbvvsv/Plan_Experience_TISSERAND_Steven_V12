"""Mini-cours de chaque étape, illustrés avec les chiffres de l'étude ouverte.

Les textes sont dans ``mini-cours.json``, avec leur mode d'emploi.
"""

from __future__ import annotations

import json
import operator
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from doe import analyze_interactions
from doe.conclusions import _mean_change, _visible_terms, french_number
from doe.formatting import gap_unit
from doe.interactions import CLEAR, UNKNOWN

from .etude import number

COURSES = json.loads((Path(__file__).parent / "mini-cours.json").read_text(encoding="utf-8"))["cours"]
STEPS = {
    "plan": ["choix_plan"],
    "anova": ["anova"],
    "qualite": ["qualite_r2", "residus_henry"],
    "effets": ["effets"],
    "interactions": ["interactions"],
    "surfaces": ["surfaces"],
    "reglage": ["reglage_optimal"],
    "prediction": ["prediction_confirmation"],
}
OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


def choisir(cours: dict, valeurs: dict) -> str:
    """Texte de l'exemple : première variante possible, puis tous les compléments possibles."""
    def possible(v):
        noms = re.findall(r"{(\w+)}", v["texte"])
        return all(n in valeurs for n in noms) and all(
            c["variable"] in valeurs and OPS[c["op"]](valeurs[c["variable"]], c["valeur"]) for c in v["si"]
        )

    exemple = cours["exemple"]
    texte = next((v["texte"] for v in exemple["variantes"] if possible(v)), None)
    if texte is None:
        return exemple["secours"]
    suite = [v["texte"] for v in exemple["complements"] if possible(v)]
    return " ".join([texte, *suite]).format_map(valeurs)


def _signe_p(p):
    return "< 0,001" if p < 0.001 else f"= {p:.3f}".replace(".", ",") if p < 0.1 else f"= {p:.2f}".replace(".", ",")


def _frequence(p):
    if p < 0.001:
        return "moins d'une fois sur 1 000"
    if p < 0.01:
        return f"environ {max(1, round(p * 1000))} fois sur 1 000"
    return f"environ {round(p * 100)} fois sur 100"


def _r2(x):
    return f"{x:.2f}".replace(".", ",").replace("-", "−")


def valeurs(result, diagnostic, conclusion, interactions, *, unites=None, option=None, nom_plan=None,
            variation=None, meilleur=None, modeles=None, mesures_confirmation=()):
    """``unites`` : {nom: unité}. ``meilleur`` : première ligne de optimize_responses."""
    unites = unites or {}
    stat, alpha = result.fit_statistics, result.config.alpha

    def u(x, nom, chiffres=3):
        return f"{french_number(float(x), chiffres)} {unites.get(nom, '')}".strip()

    def ecart_de(x, nom):
        return f"{french_number(float(x))} {gap_unit(unites.get(nom, ''))}".strip()

    def niveau(x, nom):
        return str(x) if nom in result.categorical_factors else u(x, nom, 4)

    y = result.response
    v = {
        "simulation": bool(result.config.deterministic),
        "n_essais": str(len(result.clean_original)), "n_facteurs": str(len(result.factors)),
        "reponse": y, "seuil_p": french_number(alpha), "niveau_confiance": f"{french_number(100 * (1 - alpha))} %",
        "methode_lenth": result.lenth is not None, "tests_possibles": bool(stat["Tests_valides"]),
        "reglage_difficile": result.split_plot is not None,
    }
    inconnues = [a for a in interactions if a.status == UNKNOWN]
    nom_plan = nom_plan or (option.title if option else None)
    if nom_plan:
        v["nom_plan"] = nom_plan
    config = option.config if option else result.config
    v["plan_voit_courbure"] = bool(config.include_quadratic)
    v["plan_voit_interactions"] = bool(config.include_interactions) and not inconnues
    if option and np.isfinite(option.detectable):
        v["effet_detectable"] = (
            ecart_de(option.detectable * variation, y) if variation
            else f"{option.detectable:.1f} fois la variation normale des mesures".replace(".", ",")
        )

    # ANOVA
    visibles = _visible_terms(result)
    if visibles is not None:
        v["n_effets_demontres"], v["n_facteurs_actifs"] = len(visibles), len(conclusion.ranking)
    visibles = visibles or set()
    table = result.anova.set_index("Source")
    def source(t):
        return ":".join(n + ("²" if t.count(n) == 2 else "") for n in dict.fromkeys(t))
    testes = {t: table.loc[source(t)] for t in visibles if source(t) in table.index and np.isfinite(table.loc[source(t), "p"])}
    if testes:
        t = min(testes, key=lambda k: (testes[k]["p"], -testes[k]["F"]))
        v["terme_net"] = f"{t[0]} (courbure)" if len(t) == 2 and t[0] == t[1] else " × ".join(t)
        v["f_net"], v["p_net"] = french_number(testes[t]["F"]), _signe_p(testes[t]["p"])
        v["frequence_net"] = _frequence(testes[t]["p"])
    caches = {n: table.loc[n, "p"] for n in conclusion.not_seen if n in table.index and np.isfinite(table.loc[n, "p"])}
    if caches:
        n = max(caches, key=caches.get)
        v["facteur_non_vu"], v["p_non_vu"] = n, _signe_p(caches[n])

    # Effets
    actifs = conclusion.ranking
    retenues = [a for a in interactions if a.status == CLEAR and a.message in conclusion.interactions]
    pistes = [a for a in interactions if a.status == CLEAR and a not in retenues]
    if actifs:
        n = actifs[0]
        ecart, bas, haut = _mean_change(result, n)
        v |= {"facteur_fort": n, "facteur_fort_est_choix": n in result.categorical_factors,
              "facteur_fort_courbe": (n, n) in visibles, "fort_bas": niveau(bas, n), "fort_haut": niveau(haut, n),
              "facteur_fort_interagit": any(n in (a.first, a.second) for a in retenues),
              "sens_fort": "augmente" if ecart > 0 else "baisse", "effet_fort": ecart_de(abs(ecart), y)}
    if len(actifs) > 1:
        v["facteur_second"], v["effet_second"] = actifs[1], ecart_de(abs(_mean_change(result, actifs[1])[0]), y)

    # Interactions
    v |= {"n_paires": len(interactions), "n_interactions_nettes": len(retenues), "n_interactions_pistes": len(pistes),
          "toutes_paires_inconnues": bool(interactions) and len(inconnues) == len(interactions),
          "certaines_paires_inconnues": 0 < len(inconnues) < len(interactions)}
    if pistes:
        a = min(pistes, key=lambda a: a.p if np.isfinite(a.p) else 1)
        v["piste_a"], v["piste_b"] = a.first, a.second
    if retenues:
        a = max(retenues, key=lambda a: a.amplitude)
        t = a.lines.pivot(index=a.first, columns=a.second, values="Prevision")
        plage = float(np.ptp(t.to_numpy()))
        def sens(d):
            return "ne change presque pas" if abs(d) < 0.05 * plage else f"{'augmente' if d > 0 else 'baisse'} de {ecart_de(abs(d), y)}"
        v |= {"inter_a": a.first, "inter_b": a.second, "droites_croisees": bool(a.crossing),
              "a_bas": niveau(t.index[0], a.first), "a_haut": niveau(t.index[-1], a.first),
              "b_bas": niveau(t.columns[0], a.second), "b_haut": niveau(t.columns[-1], a.second),
              "sens_b_bas": sens(t.iloc[-1, 0] - t.iloc[0, 0]), "sens_b_haut": sens(t.iloc[-1, -1] - t.iloc[0, -1])}

    # Qualité
    v["r2"], v["r2_predit_disponible"] = _r2(stat["R2"]), bool(np.isfinite(stat["R2_predit"]))
    if v["r2_predit_disponible"]:
        v |= {"r2_ajuste": _r2(stat["R2_ajuste"]), "r2_predit": _r2(stat["R2_predit"]), "r2_predit_val": stat["R2_predit"],
              "ecart_ajuste_predit": stat["R2_ajuste"] - stat["R2_predit"], "erreur_prevision": ecart_de(stat["Erreur_prevision"], y)}
    manque = result.lack_of_fit.loc[result.lack_of_fit["Source"] == "Manque d'ajustement", "p"].dropna()
    v["manque_ajustement"] = bool(len(manque) and manque.iloc[0] <= alpha)

    # Résidus
    v["residus_disponibles"] = diagnostic.available
    if diagnostic.available:
        t = diagnostic.influence
        r = t["Residu_standardise"].abs()
        if r.notna().any():
            i = int(r.idxmax())
            essais = result.clean_original
            v |= {"residu_essai": str(int(essais["RunOrder"].iloc[i]) if "RunOrder" in essais else i + 1),
                  "residu_max": _r2(r[i]), "residu_max_val": float(r[i])}
            if result.transform in (None, 1):
                v |= {"residu_mesure": u(t["Valeur_observee"][i], y, 4), "residu_calcule": u(t["Valeur_ajustee"][i], y, 4)}
        p = diagnostic.tests.set_index("Test")["p"].get("Shapiro-Wilk (normalité)")
        if p is not None and np.isfinite(p):
            v["normalite_ok"] = bool(p > alpha)

    # Carte : les deux réglages chiffrés qui comptent le plus
    chiffres = [n for n in [*actifs, *result.factors] if n in result.quantitative_factors]
    chiffres = list(dict.fromkeys(chiffres))[:2]
    if len(chiffres) == 2:
        from doe.plots import _default_hold_values
        gx, gy = (np.linspace(*map(float, result.physical_domain(n)), 45) for n in chiffres)
        xx, yy = np.meshgrid(gx, gy)
        f = pd.DataFrame({n: _default_hold_values(result)[n] for n in result.factors}, index=range(xx.size))
        f[chiffres[0]], f[chiffres[1]] = xx.ravel(), yy.ravel()
        z = result.predict_physical(f)["mean"].to_numpy()
        v |= {"carte_x": chiffres[0], "carte_y": chiffres[1], "carte_min": u(z.min(), y), "carte_max": u(z.max(), y)}
        for nom, i in (("min", int(z.argmin())), ("max", int(z.argmax()))):
            l, c = divmod(i, 45)
            v |= {f"{nom}_x": u(gx[c], chiffres[0]), f"{nom}_y": u(gy[l], chiffres[1]),
                  f"{nom}imum_interieur": 0 < l < 44 and 0 < c < 44}

    # Réglage conseillé, prévision, confirmation
    if meilleur is not None:
        modeles = modeles or {y: result}
        v["reglage_conseille"] = ", ".join(f"{n} {niveau(meilleur[n], n)}" for n in result.factors)
        v["previsions"] = ", ".join(f"{n} {u(meilleur[f'Prediction_{n}'], n)}" for n in modeles)
        v["desirabilite"] = _r2(meilleur["Desirabilite_globale"])
        v["desirabilite_min_val"] = float(min(meilleur[f"Desirabilite_{n}"] for n in modeles))
        bords = []
        for n in result.quantitative_factors:
            bas, haut = map(float, result.physical_domain(n))
            if min(meilleur[n] - bas, haut - meilleur[n]) < 0.01 * (haut - bas):
                bords.append(f"« {n} »")
        v["reglages_au_bord"], v["liste_au_bord"] = len(bords), ", ".join(bords)
        essais = [float(x) for x in mesures_confirmation]
        ligne = result.predict_physical(meilleur[result.factors].to_frame().T.infer_objects(), alpha, len(essais) or 3).iloc[0]
        v["prevision"] = u(ligne["mean"], y)
        bas, haut = ligne["obs_ci_lower"], ligne["obs_ci_upper"]
        if np.isfinite(bas) and np.isfinite(haut):
            v |= {"conf_bas": u(bas, y), "conf_haut": u(haut, y), "confirmation": "a_faire"}
            if essais:
                m = float(np.mean(essais))
                v |= {"confirmation": "oui" if bas <= m <= haut else "non", "moyenne_confirmation": u(m, y),
                      "n_confirmation": f"{len(essais)} essai{'s' if len(essais) > 1 else ''}", "n_confirmation_val": len(essais)}
    return v


def lesson(step: str, values: dict[str, Any]) -> list[dict[str, Any]]:
    """Cours d'une étape, textes remplis, prêts à afficher."""
    values = {"seuil_p": "0,05", **values}
    answer = []
    for course in COURSES:
        if course["id"] not in STEPS[step]:
            continue
        sections = [
            {
                "title": section["titre"],
                "text": section.get("texte", "").format_map(values),
                "points": [
                    [point["mot"], point["texte"].format_map(values)] for point in section.get("points", [])
                ],
            }
            for section in course["sections"]
        ]
        example = choisir(course, values)
        if step == "reglage" and "reglage_conseille" in values and "desirabilite" not in values:
            example = (
                f"Réglage conseillé : {values['reglage_conseille']}. Le modèle prévoit {values['previsions']}. "
                "Vous n'avez donné aucune limite : le logiciel cherche la meilleure valeur possible, avec la "
                "même importance pour chaque mesure."
            )
        answer.append(
            {
                "title": course["titre"],
                "key": course["phrase_cle"],
                "sections": sections,
                "example_title": course["exemple"]["titre"],
                "example": example,
            }
        )
    return answer


def study_values(analysis: Any, response: str) -> dict[str, Any]:
    """Chiffres d'une étude mesurée. Le réglage est celui que montre l'écran, déjà arrondi."""
    study, best = analysis.study, analysis.best()
    row = dict(best["settings"])
    limited = any(item["goal"] in {"target", "limit"} or item["limit"] is not None for item in study["responses"])
    for item in best["predictions"]:
        row[f"Prediction_{item['response']}"] = item["mean"]
        row[f"Desirabilite_{item['response']}"] = best["notes"][item["response"]]
    row["Desirabilite_globale"] = best["note"]
    measured = [number(v, response, False) for v in (study.get("confirmation") or {}).get(response, [])]
    result = analysis.models[response]
    values = valeurs(
        result,
        analysis.diagnostics[response],
        analysis.conclusions[response],
        analyze_interactions(result) if len(analysis.factors) > 1 else [],
        unites={item["name"]: item["unit"] for item in [*study["factors"], *study["responses"]]},
        nom_plan=study["plan"]["title"],
        meilleur=pd.Series(row, dtype=object),
        modeles=analysis.models,
        mesures_confirmation=[value for value in measured if value is not None],
    )
    if not limited:
        for name in ("desirabilite", "desirabilite_min_val"):
            values.pop(name, None)
    return values


def plan_values(option: Any, simulation: bool, factors: int) -> dict[str, Any]:
    values = {
        "simulation": simulation,
        "nom_plan": option.title,
        "n_essais": str(option.runs),
        "n_facteurs": str(factors),
        "plan_voit_courbure": bool(option.config.include_quadratic),
        "plan_voit_interactions": bool(option.config.include_interactions),
    }
    if np.isfinite(option.detectable):
        values["effet_detectable"] = (
            f"{option.detectable:.1f} fois la variation normale des mesures".replace(".", ",")
        )
    return values
