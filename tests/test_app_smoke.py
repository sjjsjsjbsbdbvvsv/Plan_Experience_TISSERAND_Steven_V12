from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_streamlit_application_starts_without_exception():
    app = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    assert not app.exception
    assert app.title
    assert app.title[0].value.startswith("Plan d'Expérience TISSERAND")
    assert len(app.tabs) == 5


def test_guided_button_generates_2_power_4_with_three_center_points():
    app = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    next(button for button in app.button if button.label == "Générer le plan recommandé").click().run()
    assert not app.exception
    assert len(app.session_state["design_result"].design) == 19
