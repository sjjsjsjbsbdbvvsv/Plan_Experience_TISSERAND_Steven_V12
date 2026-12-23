"""Une étude complète faite à l'écran, comme une personne, avec de vraies mesures publiées.

Hoang, Pham et Tran, Scientific Reports, 2026, licence CC BY, https://doi.org/10.1038/s41598-026-58677-7
Usage : python etude_complete.py DOSSIER_CAPTURES (--adresse URL | --fenetre http://127.0.0.1:9222)
"""

import argparse
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

CASES = json.loads((Path(__file__).parents[2] / "logiciel" / "exemples" / "cas_usage.json").read_text(encoding="utf-8"))
PUBLISHED = json.loads(
    (Path(__file__).parents[2] / "logiciel" / "exemples" / "protege_tibia.json").read_text(encoding="utf-8")
)
# Valeurs imprimées dans l'article : R², R² ajusté, R² prédit, puis p des interactions et des courbures.
ARTICLE = {
    "Écart de forme": ["99,4 %", "98,2 %", "89,8 %"],
}

CONTEXT = {
    "reason": "Trop de pièces refusées depuis le changement de moule",
    "incidents": "Arrêt de 2 heures après l'essai 8\nReprise sans dérive visible",
}


def french(value) -> str:
    return f"{value:g}".replace(".", ",")


class Course:
    def __init__(self, page, folder: Path) -> None:
        self.page, self.folder, self.count, self.errors = page, folder, 0, []
        page.on("console", lambda m: self.errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: self.errors.append(str(e)))

    def picture(self, name: str) -> None:
        self.page.wait_for_timeout(700)
        seen = self.page.locator("body").inner_text()
        for code in ("${", "undefined", "NaN", "[object", "d'calcul", "l'calcul"):
            assert code not in seen, f"Du code s'affiche à l'écran « {name} » : {seen[max(0, seen.find(code) - 80) :][:200]}"
        self.count += 1
        self.page.screenshot(path=self.folder / f"{self.count:02d}-{name}.png")

    def text(self) -> str:
        return self.page.locator("#main").inner_text().replace("\u00a0", " ").replace("\u202f", " ")

    def expect(self, *wanted: str) -> None:
        for _ in range(60):
            seen = self.text()
            missing = [item for item in wanted if item.lower() not in seen.lower()]
            if not missing:
                return
            self.page.wait_for_timeout(250)
        raise AssertionError(f"Absent de l'écran : {missing}\n---\n{seen[:3000]}")

    def fill(self, path: str, value) -> None:
        self.page.locator(f'[data-f="{path}"]').fill(value if isinstance(value, str) else french(value))

    def describe(self) -> None:
        page = self.page
        page.get_by_role("button", name="Nouvelle étude", exact=True).dblclick()
        self.expect("Que voulez-vous améliorer")
        self.fill("name", "Protège-tibia au complet")
        for key, items in (("factors", PUBLISHED["factors"]), ("responses", PUBLISHED["responses"])):
            for index in range(len(items)):
                if not page.locator(f'[data-f="{key}.{index}.name"]').count():
                    page.locator(f'[data-add="{key}"]').click()
                    page.locator(f'[data-f="{key}.{index}.name"]').wait_for()
        for index, factor in enumerate(PUBLISHED["factors"]):
            for field in ("name", "low", "unit"):
                self.fill(f"factors.{index}.{field}", factor[field])
        # Oubli volontaire du maximum : le logiciel doit le dire et ne pas avancer.
        page.locator("#toplan").click()
        page.locator("#problem:not([hidden])").wait_for()
        self.picture("oubli-signale")
        for index, factor in enumerate(PUBLISHED["factors"]):
            self.fill(f"factors.{index}.high", factor["high"])
        for index, response in enumerate(PUBLISHED["responses"]):
            self.fill(f"responses.{index}.name", response["name"])
            self.fill(f"responses.{index}.unit", response["unit"])
            page.locator(f'[data-f="responses.{index}.goal"]').select_option(response["goal"])
        # Seuil choisi pour l'essai du logiciel, il ne vient pas de l'article.
        self.fill("responses.0.useful", "0,35")
        self.picture("description")
        page.locator("#toplan").click()

    def plan(self) -> None:
        page = self.page
        self.expect("Quel plan vous faut-il", "Conseillé")
        page.locator('[data-need="extremes_risky"]').check()
        self.expect("Box-Behnken")
        page.locator('[data-need="maximum_runs"]').fill("20")
        page.locator('[data-need="maximum_runs"]').press("Tab")
        self.expect("Box-Behnken", "Conseillé")
        self.picture("plan-conseille")
        page.locator("#learn").click()
        self.expect("Quel plan pour quelle question")
        self.picture("comprendre-les-plans")
        page.locator("#choose").click()

    def measure(self) -> None:
        page = self.page
        left = {}
        for *settings, gap, mass in PUBLISHED["runs"]:
            left.setdefault(tuple(french(v) for v in settings), []).append((gap, mass))
        total = len(PUBLISHED["runs"])
        for number in range(1, total + 1):
            self.expect(f"Essai {number} sur {total}")
            shown = page.locator("#run dd").evaluate_all("e => e.map(x => x.firstChild.textContent.trim())")
            values = left[tuple(shown)].pop(0)
            page.locator('[data-v="0"]').fill(french(values[0]))
            if number == 7:
                page.locator('[data-v="1"]').press("Enter")
                self.expect("il manque la mesure « Masse »")
                self.picture("mesure-oubliee")
            page.locator('[data-v="1"]').fill(french(values[1]))
            if number == 1:
                self.picture("saisie-essai")
            # Un double-clic ne doit pas faire sauter un essai.
            page.locator("#run button.go").click(click_count=2 if number == 3 else 1)
            page.locator("#problem:not([hidden])").or_(
                page.get_by_text(f"Essai {min(number + 1, total)} sur {total}")
            ).first.wait_for()
            if page.locator("#problem:not([hidden])").count():  # Valeur inhabituelle : on confirme.
                page.wait_for_timeout(800)
                page.locator("#run button.go").click()
        self.expect("Tous les essais sont mesurés")
        assert not any(left.values()), "Le plan ne contient pas tous les essais publiés"
        page.locator('#main [data-go="resultats"]').click()

    def results(self) -> None:
        page = self.page
        steps = [
            ("anova", ["Quels effets sont prouvés", "494,5", "Pression de maintien × Temps de refroidissement"]),
            ("qualite", ["Peut-on croire le modèle", "99,4 %", "89,8 %"]),
            ("effets", ["Qu'est-ce qui compte", "Pression de maintien compte", "trop faible pour compter", "Prouvé, et assez grand"]),
            ("interactions", ["Interaction nette", "Pression de maintien et Temps de refroidissement interagissent"]),
            ("surfaces", ["Où est la bonne zone", "Écart de forme selon"]),
            ("reglage", ["Le réglage conseillé", "43,8", "60"]),
            ("prediction", ["Que donnera un autre réglage", "confirmer ce réglage"]),
        ]
        for index, (name, wanted) in enumerate(steps):
            page.locator(f'.steps [data-step="{index}"]').click()
            self.expect(*wanted)
            self.picture(f"{name}-resultat")
            page.locator('[data-tab="detail"]').click()
            if name == "qualite":
                self.expect(*ARTICLE["Écart de forme"], "Shapiro-Wilk")
            self.picture(f"{name}-detail")
            page.locator('[data-tab="comprendre"]').click()
            self.expect("Dans votre étude", "Les pièges")
            assert "{" not in self.text(), f"Texte non rempli dans le cours {name}"
            self.picture(f"{name}-comprendre")
        page.locator('.steps [data-step="4"]').click()
        page.locator('[data-chart="surface"]').click()
        page.locator("#map canvas").first.wait_for()
        self.picture("surface-3d")
        page.locator('.steps [data-step="5"]').click()
        self.expect("À ne pas appliquer sans vérifier", "À confirmer")
        page.locator('#main .conf [data-go="confirmer"]').click()
        self.expect("Confirmez avant de décider", "Attendu autour de")
        self.picture("a-confirmer")
        for piece, (gap, mass) in enumerate([(0.5, 119.1), (0.54, 119.3), (0.52, 119.2)]):
            page.locator(f'[data-c="0.{piece}"]').fill(french(gap))
            page.locator(f'[data-c="1.{piece}"]').fill(french(mass))
        page.locator("#confirm").click()
        self.expect("Le réglage est confirmé", "✓ Confirmé")
        self.picture("confirmation")

    def report(self, documents: Path | None) -> None:
        page = self.page
        page.locator('#nav [data-go="rapport"]').click()
        for question, answer in CONTEXT.items():
            page.locator(f'[data-ctx="{question}"]').fill(answer)
        page.locator('[data-export="pdf"]').click()
        page.locator("#done button").first.wait_for(timeout=60000)
        self.expect("Rapport Protège-tibia au complet.pdf")
        page.locator('#main [data-export="excel"]').click()
        self.expect("Protège-tibia au complet.xlsx")
        self.picture("rapport")
        if documents:
            for name in ("Rapport Protège-tibia au complet.pdf", "Protège-tibia au complet.xlsx"):
                found = list(documents.rglob(name))
                assert found and found[0].stat().st_size > 5000, f"{name} absent de {documents}"
        page.locator('#nav [data-go="accueil"]').click()
        self.expect("Protège-tibia au complet", "15 essais sur 15")
        assert not page.locator("#main [data-open]", has_text="Étude sans nom").count(), "Étude créée deux fois"
        self.picture("accueil")
        page.locator("#main [data-open]", has_text="Protège-tibia au complet").first.click()
        page.locator('#nav [data-go="rapport"]').click()
        for question, answer in CONTEXT.items():
            assert page.locator(f'[data-ctx="{question}"]').input_value() == answer, f"Réponse perdue : {question}"

    def failed_run(self) -> None:
        """Une pièce ratée après coup : on continue sans elle, puis on annule."""
        page = self.page
        page.locator('#nav [data-go="accueil"]').click()
        page.locator("#main [data-open]", has_text="Protège-tibia au complet").first.click()
        self.expect("Quels effets sont prouvés")
        page.locator('#nav [data-go="essais"]').click()
        self.expect("Essai 1 sur 15")
        page.locator('[data-v="0"]').fill("")
        page.locator("#skip").click()
        page.get_by_role("button", name="Continuer sans").click()
        self.expect("Tous les essais sont traités", "manquante")
        self.picture("essai-impossible")
        page.locator('#main [data-go="resultats"]').click()
        page.locator('.steps [data-step="1"]').click()
        self.expect("Un essai n'a pas de mesure sur 15")
        self.picture("qualite-sans-un-essai")
        page.locator("#undo").click()
        page.locator('#nav [data-go="essais"]').click()
        self.expect("Tous les essais sont mesurés")

    def use_case(self) -> None:
        """Partir d'un cas d'usage."""
        page = self.page
        page.locator('#nav [data-go="accueil"]').click()
        self.expect("Partir d'un cas d'usage", "Réglages peu vérifiés")
        assert page.locator(".cases button").count() == len(CASES)
        page.locator('[data-new="cas:injection"]').click()
        self.expect("Plages à adapter avant de commencer", "Roslan")
        self.picture("cas-usage")
        page.locator("#toplan").click()
        self.expect("Quel plan vous faut-il", "Conseillé")

    def training(self) -> None:
        """Ouvrir chaque leçon, bouger un curseur, répondre et agrandir une image."""
        page = self.page
        page.locator('#nav [data-go="formation"]').click()
        self.expect("Apprendre par l'exemple", "Une équerre")
        self.picture("formation")
        for level in (1, 2, 3, 4, 5):
            page.locator(f'[data-lesson="{level}"]').click()
            lesson = page.frame_locator("iframe")
            lesson.locator("footer").wait_for()
            assert page.locator("iframe").bounding_box()["height"] > 400
            lesson.locator("input[type=range]").first.press("ArrowLeft")
            lesson.locator("section [data-q]").first.click()
            lesson.locator(".rep:not([hidden])").first.wait_for()
            lesson.locator("[data-i]").first.click()
            assert lesson.locator("#dg img").evaluate("image => image.decode().then(() => image.naturalWidth > 0)")
            lesson.locator("#dc").click()
            self.picture(f"formation-niveau-{level}")
            page.locator('[data-lesson="0"]').click()

    def previous_version(self) -> None:
        """Une étude faite avec la version 13.0.0 s'ouvre avec ses mesures et sa confirmation."""
        page = self.page
        page.locator('#nav [data-go="accueil"]').click()
        page.locator("#main [data-open]", has_text="Étude de la version 13.0.0").click()
        self.expect("Quels effets sont prouvés", "494,5")
        page.locator('#nav [data-go="confirmer"]').click()
        self.expect("Le réglage est confirmé")
        self.picture("etude-version-precedente")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("captures", type=Path)
    parser.add_argument("--adresse")
    parser.add_argument("--fenetre", help="adresse de contrôle de la vraie fenêtre WebView2")
    parser.add_argument("--documents", type=Path)
    parser.add_argument("--ancienne", action="store_true", help="une étude de la version 13.0.0 est dans Documents")
    parser.add_argument("--navigateur", help="chemin de Chrome")
    options = parser.parse_args()
    options.captures.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as tools:
        if options.fenetre:
            browser = tools.chromium.connect_over_cdp(options.fenetre)
            page = browser.contexts[0].pages[0]
        else:
            browser = tools.chromium.launch(executable_path=options.navigateur, args=["--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": 1360, "height": 860})
            page.goto(options.adresse)
        page.set_default_timeout(20000)
        course = Course(page, options.captures)
        try:
            page.get_by_role("button", name="Nouvelle étude", exact=True).wait_for()
            course.picture("premier-accueil")
            for part in (course.describe, course.plan, course.measure, course.results):
                part()
                print("réussi :", part.__name__, flush=True)
            course.report(options.documents)
            print("réussi : report", flush=True)
            course.failed_run()
            print("réussi : failed_run", flush=True)
            course.use_case()
            print("réussi : use_case", flush=True)
            course.training()
            print("réussi : training", flush=True)
            if options.ancienne:
                course.previous_version()
                print("réussi : previous_version")
        except BaseException:
            course.picture("ECHEC")
            print("Messages de la page :", course.errors)
            raise
        assert not course.errors, course.errors
    return 0


if __name__ == "__main__":
    sys.exit(main())
