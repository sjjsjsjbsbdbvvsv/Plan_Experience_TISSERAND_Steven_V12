"""Le récit de l'étude dans le rapport : du contexte au choix du plan, puis la conclusion.

Chaque chapitre est une donnée simple (textes, listes, tableau), écrite par des règles à partir de
l'étude et de ses calculs. Un autre rédacteur peut donc reprendre ces textes sans toucher aux chiffres.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from doe.advisor import GOAL_QUESTIONS
from doe.conclusions import RELIABLE, french_number
from doe.formatting import gap_unit, measure_text
from doe.reporting import Chapter

from .etude import UserError, advice_for
from .resultats import BAD, FREE, GOOD, Analysis, has_limit, limits_text, within

LONGEST_ANSWER = 1000
_GOALS = {"minimize": "La plus petite valeur", "maximize": "La plus grande valeur", "target": "Une valeur précise", "limit": "Respecter une limite"}


@dataclass(frozen=True, slots=True)
class Question:
    """Ce que le logiciel ne peut pas deviner. Toutes les réponses sont facultatives."""

    id: str
    text: str
    example: str
    title: str


QUESTIONS = (
    Question("author", "Qui a mené l'étude ?", "Nom, service", "Étude menée par"),
    Question("reason", "Pourquoi cette étude ?", "Trop de pièces refusées depuis le changement de moule", ""),
    Question("equipment", "Sur quelle machine, avec quel outillage ?", "Presse 80 t, moule à 2 empreintes", "Machine et outillage"),
    Question("material", "Avec quelle matière, quelles pièces ?", "PP recyclé, lot 2154", "Matière et pièces"),
    Question("measurement", "Comment avez-vous mesuré ?", "Pied à coulisse, moyenne de 3 pièces par essai", "Moyen de mesure"),
    Question("fixed", "Qu'est-ce qui est resté fixe ?", "Vitesse d'injection, opérateur", "Resté fixe"),
    Question("incidents", "Que s'est-il passé pendant les essais ?", "Arrêt de 2 heures après l'essai 8", "Déroulement"),
    Question("decision", "Qu'avez-vous décidé ?", "Appliquer ce réglage en série dès lundi", "Décision"),
)  # fmt: skip
_FOR_SIMULATION = {
    "equipment": ("Avec quel logiciel de calcul, quel modèle ?", "Moldex3D, maillage de 2 mm", "Logiciel et modèle"),
    "material": ("Quelle matière et quelle pièce sont simulées ?", "PA66 chargé verre, carte du fournisseur", "Matière et pièce"),
    "measurement": ("Où lisez-vous le résultat du calcul ?", "Déplacement maximal sur le bord", "Résultat lu"),
    "incidents": ("Des calculs ont-ils posé problème ?", "Le calcul 7 a été relancé avec un maillage plus fin", "Déroulement"),
}  # fmt: skip


def questions(study: dict[str, Any]) -> list[Question]:
    """Les questions, avec les mots qui conviennent à des essais ou à des calculs."""
    adapted = _FOR_SIMULATION if study["needs"]["simulation"] else {}
    return [Question(item.id, *adapted[item.id]) if item.id in adapted else item for item in QUESTIONS]


def clean_answers(sent: dict[str, Any]) -> dict[str, str]:
    """Garde les réponses connues et non vides, lignes comprises."""
    answers = {}
    for item in QUESTIONS:
        lines = [" ".join(line.split()) for line in str(sent.get(item.id) or "").splitlines()]
        text = "\n".join(line for line in lines if line)
        if len(text) > LONGEST_ANSWER:
            raise UserError(f"« {item.text} » : réponse trop longue, {LONGEST_ANSWER} caractères au plus.")
        if text:
            answers[item.id] = text
    return answers


@dataclass(frozen=True, slots=True)
class Story:
    """Les chapitres qui entourent l'analyse."""

    summary: Chapter
    opening: list[Chapter]
    closing: list[Chapter]


def write_story(study: dict[str, Any], analysis: Analysis) -> Story:
    answers = clean_answers(study.get("context") or {})
    titles = {item.id: item.title for item in questions(study)}

    def told(*names: str) -> list[tuple[str, str]]:
        return [(titles[name], answers[name]) for name in names if name in answers]

    best = analysis.best()
    checks = analysis.confirm(best["settings"], study.get("confirmation") or {})
    verdict = _verdict(study, analysis, best, checks)
    runs = _runs_word(study)
    size = _count(len(study["factors"]), "réglage")
    purpose = study["purpose"] or GOAL_QUESTIONS[study["needs"]["goal"]]
    summary = Chapter(
        "resume",
        "",
        lead=verdict,
        facts=[
            ("Travail fait", f"{_count(len(study['runs']), runs)} sur {size}, plan {study['plan']['title']}"),
            *told("decision"),
        ],
    )
    opening = [
        Chapter(
            "contexte",
            "Pourquoi cette étude",
            paragraphs=[answers["reason"]] if "reason" in answers else [],
            facts=[
                *told("author"),
                ("But", purpose),
                ("Question posée au plan", GOAL_QUESTIONS[study["needs"]["goal"]]),
            ][: None if study["purpose"] else -1],
            table=[_wanted(item) for item in study["responses"]],
        ),
        _factors_chapter(study, told("fixed")),
        _plan_chapter(study),
        _runs_chapter(study, analysis, told("equipment", "material", "measurement", "incidents")),
    ]
    closing = [
        _closing_chapter(study, analysis, best, checks, verdict, told("decision")),
        Chapter("suite", "Et maintenant", bullets=_next_steps(study, analysis, checks)),
    ]
    return Story(summary, opening, closing)


def _runs_word(study: dict[str, Any]) -> str:
    return "calcul" if study["needs"]["simulation"] else "essai"


def _count(number: int, word: str) -> str:
    return f"{number} {word}{'s' if number > 1 else ''}"


def _value(value: float, unit: str) -> str:
    return f"{french_number(value, 4)}\u00a0{unit}".strip()


def _measure(value: float, unit: str, digits: int) -> str:
    """Une valeur mesurée ou prévue, avec les décimales de la mesure."""
    return f"{measure_text(value, digits)}\u00a0{unit}".strip()


def _wanted(response: dict[str, Any]) -> dict[str, str]:
    unit = response["unit"]
    limit = limits_text(response, lambda value: _value(value, unit)) if has_limit(response) else "Aucune"
    row = {"Mesure": response["name"], "Recherché": _GOALS[response["goal"]], "Limite demandée": limit}
    if response.get("useful"):
        row["Écart qui compte"] = _value(response["useful"], gap_unit(unit))
    return row


def _factors_chapter(study: dict[str, Any], facts: list[tuple[str, str]]) -> Chapter:
    rows = []
    any_hard = any(factor["hard"] for factor in study["factors"])
    for factor in study["factors"]:
        if factor["kind"] == "categorical":
            tried = ", ".join(factor["levels"])
        else:
            tried = f"De {_value(factor['low'], '')} à {_value(factor['high'], factor['unit'])}"
        row = {"Réglage": factor["name"], "Valeurs essayées": tried}
        if any_hard:
            row["Changement"] = "Long ou difficile" if factor["hard"] else "Facile"
        rows.append(row)
    count = len(study["factors"])
    lead = "Un seul réglage a varié." if count == 1 else f"{count} réglages ont varié ensemble."
    return Chapter("reglages", "Ce qui a été réglé", lead=lead, facts=facts, table=rows)


def _plan_chapter(study: dict[str, Any]) -> Chapter:
    plan, needs, runs = study["plan"], study["needs"], _runs_word(study)
    try:
        advice = advice_for(study)
        options = [advice.best, *(option for _, option in advice.alternatives)]
    except UserError:
        # La description a pu changer depuis le choix du plan. Le plan fait reste valable.
        options = []
    chosen = next((option for option in options if option.title == plan["title"]), None)
    count = len(study["runs"])
    facts = []
    if needs["maximum_runs"]:
        facts.append(("Budget prévu", f"{_count(needs['maximum_runs'], runs)} au plus"))
    if needs["minutes"]:
        facts.append(("Durée prévue", _duration(count * needs["minutes"])))
    if needs["extremes_risky"]:
        facts.append(("Contrainte", "Ne pas pousser tous les réglages à l'extrême en même temps"))
    paragraphs = [plan["reason"]]
    if needs["simulation"]:
        paragraphs.append("Chaque calcul donne toujours la même valeur : aucun n'a besoin d'être répété.")
    else:
        if repeated := _repeated_runs(study):
            verb = "essai reprend" if repeated == 1 else "essais reprennent"
            paragraphs.append(
                f"{repeated} {verb} des réglages déjà essayés, pour mesurer la variation normale. Chaque "
                "effet lui est comparé."
            )
        if any(factor["hard"] for factor in study["factors"]) and plan["metadata"].get("split_plot"):
            paragraphs.append("Les essais sont regroupés pour changer moins souvent le réglage difficile.")
        elif plan["metadata"].get("randomized"):
            paragraphs.append(
                "L'ordre des essais est tiré au sort, pour qu'une dérive de la machine ne passe pas pour "
                "l'effet d'un réglage."
            )
    bullets = []
    if chosen is not None:
        bullets = [f"Il montre {text}." for text in chosen.learns] + [f"Limite : {_lower(text)}" for text in chosen.limits]
    return Chapter(
        "plan",
        "Choix du plan de calculs" if needs["simulation"] else "Choix du plan d'essais",
        lead=f"{plan['title']}, {_count(count, runs)}.",
        paragraphs=paragraphs,
        bullets=bullets,
        facts=facts,
    )


def _lower(text: str) -> str:
    return text[:1].lower() + text[1:]


def _duration(minutes: float) -> str:
    hours, rest = divmod(round(minutes), 60)
    return " ".join(part for part in (f"{hours} h" if hours else "", f"{rest} min" if rest else "") if part) or "0 min"


def _repeated_runs(study: dict[str, Any]) -> int:
    return len(study["runs"]) - len({tuple(run["settings"]) for run in study["runs"]})


def _runs_chapter(study: dict[str, Any], analysis: Analysis, facts: list[tuple[str, str]]) -> Chapter:
    runs = _runs_word(study)
    if study["source"]:
        facts = [*facts, ("Source des mesures", f"{study['source']['text']}. {study['source']['url']}")]
    rows = []
    for response in study["responses"]:
        values = analysis.table[response["name"]]
        low, high = int(values.argmin()), int(values.argmax())
        digits = analysis.digits(response["name"])
        row = {
            "Mesure": response["name"],
            "La plus basse": f"{_measure(values.iloc[low], response['unit'], digits)} ({runs} {low + 1})",
            "La plus haute": f"{_measure(values.iloc[high], response['unit'], digits)} ({runs} {high + 1})",
            "Moyenne": _measure(values.mean(), response["unit"], digits),
        }
        if any(map(has_limit, study["responses"])):
            measured = values.dropna()
            inside = sum(within(response, value) for value in measured)
            row["Dans la limite"] = f"{inside} sur {len(measured)}" if has_limit(response) else "–"
        rows.append(row)
    missing = [i for i, run in enumerate(study["runs"], 1) if None in run["values"]]
    if missing:
        which = f"l'{runs} {missing[0]}" if runs == "essai" else f"le calcul {missing[0]}"
        if len(missing) > 1:
            which = f"les {runs}s {', '.join(map(str, missing[:-1]))} et {missing[-1]}"
        facts = [*facts, ("Sans mesure complète", f"{which[:1].upper()}{which[1:]} : l'analyse s'appuie sur les autres")]
    notes = [f"{runs.capitalize()} {i} : {run['note']}" for i, run in enumerate(study["runs"], 1) if run["note"]]
    return Chapter(
        "essais",
        "Déroulement des calculs" if study["needs"]["simulation"] else "Réalisation des essais",
        bullets=notes,
        facts=facts,
        table=rows,
        show_runs=True,
    )


def _verdict(study: dict[str, Any], analysis: Analysis, best: dict[str, Any], checks: list[dict[str, Any]]) -> str:
    """La réponse à la question de départ, en une phrase."""
    if not any(conclusion.ranking for conclusion in analysis.conclusions.values()):
        return "L'étude ne démontre l'effet d'aucun réglage : elle ne permet pas de conseiller un changement."
    if not best["trusted"]:
        new = "nouveau calcul" if study["needs"]["simulation"] else "nouvel essai"
        return f"Le modèle propose un réglage, mais il prévoit mal un {new} : ce n'est qu'une piste à vérifier."
    if any(item["status"] == BAD for item in best["predictions"]):
        start = "Aucun réglage ne tient toutes les limites demandées ; celui-ci s'en approche le plus"
    elif any(map(has_limit, study["responses"])):
        start = "Un réglage tient les limites demandées, d'après le calcul"
    else:
        start = "L'étude permet de conseiller un réglage"
    if study["needs"]["simulation"]:
        return _simulation_verdict(start, checks)
    if any(item.get("confirmed") is False for item in checks):
        return f"{start}, mais les essais de confirmation s'écartent de la prévision."
    if any(item["count"] and not item["within_limit"] for item in checks) and "tient les" in start:
        return f"{start}, mais une limite est dépassée lors des essais de confirmation."
    if all(item.get("confirmed") for item in checks):
        return f"{start}. Les essais de confirmation l'ont vérifié."
    return f"{start}. Il reste à le confirmer par des essais."


def _simulation_verdict(start: str, checks: list[dict[str, Any]]) -> str:
    if any(item.get("confirmed") is False for item in checks):
        return f"{start}, mais le calcul de vérification s'écarte de la prévision."
    if any(item["count"] and not item["within_limit"] for item in checks) and "tient les" in start:
        return f"{start}, mais une limite est dépassée lors du calcul de vérification."
    if all(item.get("confirmed") for item in checks):
        return f"{start}. Le calcul lancé à ce réglage l'a vérifié."
    return f"{start}. Il reste à lancer le calcul à ce réglage pour le vérifier."


def _next_steps(study: dict[str, Any], analysis: Analysis, checks: list[dict[str, Any]]) -> list[str]:
    """Suites à donner. Le réglage étant déjà trouvé, « cherchez-le » devient « vérifiez-le »."""
    if any(item.get("confirmed") is False for item in checks):
        ready = (
            "Ajoutez des calculs autour de ce réglage : le modèle y est trop simple."
            if study["needs"]["simulation"]
            else "Cherchez pourquoi les essais de confirmation s'écartent avant d'appliquer ce réglage."
        )
    elif all(item.get("confirmed") and item["within_limit"] for item in checks):
        ready = (
            "Le réglage conseillé est vérifié par le calcul. Une pièce réelle reste à essayer avant la production."
            if study["needs"]["simulation"]
            else "Le réglage conseillé peut être appliqué."
        )
    elif study["needs"]["simulation"]:
        ready = "Lancez le calcul au réglage conseillé, puis comparez-le à la prévision."
    else:
        ready = "Faites trois essais au réglage conseillé, puis comparez-les à la prévision."
    names: dict[str, list[str]] = {}
    for name, conclusion in analysis.conclusions.items():
        text = conclusion.next_step
        names.setdefault(ready if text.startswith("Cherchez le meilleur réglage") else text, []).append(name)
    if len(names) == 1:
        return list(names)
    return [f"{', '.join(concerned)} : {_lower(text)}" for text, concerned in names.items()]


def _closing_chapter(
    study: dict[str, Any],
    analysis: Analysis,
    best: dict[str, Any],
    checks: list[dict[str, Any]],
    verdict: str,
    facts: list[tuple[str, str]],
) -> Chapter:
    rows = []
    proved = any(conclusion.ranking for conclusion in analysis.conclusions.values())
    for expected, check in zip(best["predictions"], checks):
        sure = "Tenue d'après le calcul, à confirmer" if expected["doubt"] else "Tenue, marge d'erreur comprise"
        row = {
            "Mesure": expected["response"],
            "Attendu au réglage conseillé": _measure(expected["mean"], expected["unit"], expected["digits"]),
            "Limite demandée": {
                GOOD: sure,
                BAD: "Non tenue",
                FREE: "Aucune",
            }.get(expected["status"], "Tenue en moyenne, sans marge sûre"),
        }
        if any(item["count"] for item in checks):
            many = "" if study["needs"]["simulation"] else f" en moyenne sur {check['count']}"
            row["Calcul de vérification" if study["needs"]["simulation"] else "Essais de confirmation"] = (
                f"{_measure(check['observed'], check['unit'], check['digits'])}{many}" if check["count"] else "–"
            )
        rows.append(row)
    doubts = [
        f"Réserve sur « {name} ». {reason}"
        for name, conclusion in analysis.conclusions.items()
        if conclusion.confidence != RELIABLE
        for reason in conclusion.confidence_reasons
    ]
    if not any(item["count"] for item in checks):
        doubts += [f"Prévision de « {item['response']} » à confirmer. {item['doubt']}" for item in best["predictions"] if item["doubt"]]
    ranges = "Ces conclusions valent pour les plages essayées, pas au-delà."
    return Chapter(
        "conclusion",
        "Conclusion",
        lead=verdict,
        bullets=[*best["blocking"], *doubts, ranges],
        facts=facts,
        table=rows if proved else [],
    )
