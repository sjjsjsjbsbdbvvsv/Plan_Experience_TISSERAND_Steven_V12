from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def start():
    return AppTest.from_file(str(APP_PATH), default_timeout=45).run()


def click(app, label):
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


def fill(app):
    data = app.session_state["experiment_data"].copy()
    data["Masse pièce"] = (
        20 + (data["Température moule"] - 40) * 0.02 + data["RunOrder"] % 3 * 0.003
    )
    app.session_state["experiment_data"] = data
    app.run()


@pytest.mark.parametrize(
    ("plan", "blocks"),
    [
        ("Factoriel complet", 1),
        ("Factoriel complet", 2),
        ("Criblage Hadamard", 1),
        ("Taguchi", 1),
        ("Plan composite centré (CCD)", 2),
        ("Box-Behnken", 1),
        ("Factoriel fractionnaire", 1),
        ("Plackett-Burman", 1),
        ("Criblage définitif", 1),
    ],
)
def test_expert_plan_from_creation_to_optimization(plan, blocks):
    app = start()
    app.sidebar.radio[0].set_value("Mode expert").run()
    app.selectbox(key="custom_plan_label").set_value(plan)
    app.selectbox(key="custom_taguchi").set_value("L16")
    app.selectbox(key="custom_hadamard").set_value(8 if plan == "Factoriel fractionnaire" else 16)
    app.number_input(key="custom_blocks").set_value(blocks)
    click(app, "Générer le plan personnalisé")
    assert app.session_state["design_result"] is not None, [item.value for item in app.error]
    fill(app)
    if plan == "Taguchi":
        app.checkbox(key="analysis_interactions").set_value(False)
    click(app, "Analyser la réponse")
    assert ("Block +" in app.session_state["models"]["Masse pièce"].formula) == (blocks > 1)
    click(app, "Calculer la prédiction")
    click(app, "Rechercher le meilleur réglage")
    assert not app.error, [item.value for item in app.error]
    best = app.session_state["optimization_results"].iloc[0]
    assert best["Prediction_Masse pièce"] == pytest.approx(20, abs=0.05)


def test_hard_to_change_factor_is_grouped_and_analysed_with_its_own_error():
    app = start()
    table = app.session_state["factor_table"].copy()
    table.loc[table["Nom"] == "Température moule", "Difficile_à_changer"] = True
    app.session_state["factor_table"] = table
    app.sidebar.radio[0].set_value("Mode expert").run()
    click(app, "Générer le plan personnalisé")
    design = app.session_state["experiment_data"]
    assert (design.groupby("WholePlot")["Température moule"].nunique() == 1).all()
    fill(app)
    click(app, "Analyser la réponse")
    assert not app.error, [item.value for item in app.error]
    assert app.session_state["models"]["Masse pièce"].split_plot.whole_df == 2


def test_hard_to_change_factor_works_with_an_optimum_plan_and_blocks():
    app = start()
    table = app.session_state["factor_table"].copy()
    table.loc[table["Nom"] == "Température moule", "Difficile_à_changer"] = True
    app.session_state["factor_table"] = table
    app.sidebar.radio[0].set_value("Mode expert").run()
    app.selectbox(key="custom_plan_label").set_value("Plan composite centré (CCD)")
    app.number_input(key="custom_blocks").set_value(2)
    click(app, "Générer le plan personnalisé")
    assert app.session_state["design_result"].metadata["blocks"] == 2
    fill(app)
    data = app.session_state["experiment_data"].copy()
    data.loc[3, "Masse pièce"] = None
    app.session_state["experiment_data"] = data
    click(app, "Analyser la réponse")
    assert app.session_state["models"]["Masse pièce"].split_plot is not None
    click(app, "Calculer la prédiction")
    click(app, "Rechercher le meilleur réglage")
    assert not app.error, [item.value for item in app.error]


def test_changing_plan_never_reuses_measurements_and_needs_agreement():
    app = start()
    click(app, "Générer le plan recommandé")
    fill(app)
    button = next(item for item in app.button if item.label == "Générer le plan personnalisé")
    assert button.disabled
    next(box for box in app.checkbox if "Autoriser le remplacement" in box.label).check().run()
    app.number_input(key="custom_seed").set_value(7)
    click(app, "Générer le plan personnalisé")
    assert app.session_state["experiment_data"]["Masse pièce"].isna().all()


def test_run_by_run_entry_is_saved_and_reopened_from_its_address():
    app = start()
    click(app, "Générer le plan recommandé")
    app.radio(key="entry_mode").set_value("Un essai à la fois").run()
    next(item for item in app.number_input if item.label == "Masse pièce (g)").set_value(20.013)
    click(app, "Enregistrer et passer au suivant")
    assert app.session_state["current_run"] == 2

    other = AppTest.from_file(str(APP_PATH), default_timeout=45)
    other.query_params["projet"] = app.session_state["save_token"]
    other.run()
    assert not other.exception
    assert other.session_state["experiment_data"]["Masse pièce"].iloc[0] == 20.013


def test_example_project_still_opens():
    import doe.storage as storage

    token = storage.new_token()
    storage.write_project(token, (APP_PATH.parent / "examples/projet_exemple_v12.json").read_bytes())
    app = AppTest.from_file(str(APP_PATH), default_timeout=45)
    app.query_params["projet"] = token
    app.run()
    assert not app.exception
    assert len(app.session_state["design_result"].design) == 16


def test_advice_follows_the_answers_and_conclusions_are_written_in_plain_french():
    app = start()
    goal = next(item for item in app.radio if item.label == "Que cherchez-vous ?")
    goal.set_value("regler").run()
    assert not app.exception
    # Quatre facteurs et 20 essais au maximum : le composite, qui en demande 29, ne tient pas.
    assert app.session_state["advice"].best.title == "Plan sur mesure (D-optimal)"
    budget = next(item for item in app.number_input if item.label.startswith("Combien d'essais"))
    budget.set_value(30).run()
    assert app.session_state["advice"].best.title == "Plan composite centré"
    risky = next(item for item in app.checkbox if item.label.startswith("Pousser tous"))
    risky.set_value(True).run()
    assert app.session_state["advice"].best.title == "Box-Behnken"

    choice = next(item for item in app.radio if item.label == "Plan")
    other = app.session_state["advice"].alternatives[0][1]
    choice.set_value(1).run()
    click(app, "Générer cet autre plan")
    assert not app.exception
    assert len(app.session_state["experiment_data"]) == other.runs


def test_guided_analysis_shows_the_conclusion():
    app = start()
    click(app, "Générer le plan recommandé")
    fill(app)
    click(app, "Analyser la réponse")
    assert not app.exception
    conclusion = app.session_state["conclusions"]["Masse pièce"]
    assert conclusion.findings
    assert any("Et maintenant" in item.value for item in app.info)
