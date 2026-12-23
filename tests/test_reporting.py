"""Le rapport PDF doit se construire pour chaque type d'étude, sans interface."""

import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from reportlab.graphics.shapes import Drawing
from reportlab.pdfbase import pdfmetrics

from doe import (
    AnalysisConfig,
    ResponseGoal,
    assess_confirmation,
    compute_diagnostics,
    fit_doe_model,
    optimize_responses,
    reporting,
)
from doe.report_charts import effect_sizes, ticks
from doe.report_theme import ReportTheme, printable
from doe.reporting import build_pdf_report

ROOT = Path(__file__).parent.parent
STEPS = [
    "1. Analyse de variance",
    "2. Qualité du modèle",
    "3. Effets et interactions",
    "4. Surfaces de réponse",
    "5. Réglage optimal",
    "6. Prédiction",
]


def _study(noise=0.3, seed=1, levels=(-1.0, 0.0, 1.0)):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(itertools.product(levels, repeat=3), columns=["Température", "Pression", "Temps"])
    clean = 20 + 4 * data["Température"] - 2 * data["Pression"] + 3 * data["Température"] * data["Pression"]
    data["Retrait"] = clean + 2 * data["Température"] ** 2 + rng.normal(0, noise, len(data))
    return data


def _report(data, responses=("Retrait",), config=None, **options):
    factors = options.pop("factors", ["Température", "Pression", "Temps"])
    categorical = options.pop("categorical", [])
    models = {
        name: fit_doe_model(
            data, response=name, factors=factors, categorical_factors=categorical, config=config
        )
        for name in responses
    }
    diagnostics = {name: compute_diagnostics(model) for name, model in models.items()}
    if goals := options.get("goals"):
        options["optimization"] = optimize_responses(models, goals, samples=500)
    if check := options.pop("check", None):
        options["confirmation"] = check(options["optimization"])
    return build_pdf_report(
        project_name="Étude",
        design=data,
        models=models,
        diagnostics=diagnostics,
        design_metadata={},
        **options,
    )


@pytest.fixture
def written(monkeypatch):
    """Relève les textes et le nombre de dessins envoyés au PDF."""
    seen = {"texts": [], "drawings": 0}
    original = reporting.Paragraph

    def paragraph(text, *args, **kwargs):
        seen["texts"].append(text)
        return original(text, *args, **kwargs)

    draw = Drawing.draw

    def count(self, *args, **kwargs):
        seen["drawings"] += 1
        return draw(self, *args, **kwargs)

    monkeypatch.setattr(reporting, "Paragraph", paragraph)
    monkeypatch.setattr(Drawing, "draw", count)
    return seen


def _check_order(written):
    places = [next(i for i, text in enumerate(written["texts"]) if text.startswith(step)) for step in STEPS]
    assert places == sorted(places)


def test_full_report_follows_the_analysis_order(written):
    goal = ResponseGoal("Retrait", "minimize", 0, 14, 30)
    pdf = _report(
        _study(),
        config=AnalysisConfig(include_quadratic=True),
        goals=[goal],
        units={"Retrait": "%"},
        check=lambda best: {
            "Retrait": assess_confirmation([15.0, 15.2, 15.1], predicted_mean=best["Prediction_Retrait"][0])
        },
    )
    assert pdf.startswith(b"%PDF")
    _check_order(written)
    # Pareto, contrôle du modèle, effets, interactions, surfaces, optimum, prédiction.
    assert written["drawings"] == 7


def test_pure_noise_draws_no_surface(written):
    data = _study()
    data["Retrait"] = np.random.default_rng(4).normal(10, 1, len(data))
    _report(data, config=AnalysisConfig(include_interactions=False))
    _check_order(written)
    assert any(text.startswith("Pas de surface") for text in written["texts"])


def test_study_without_repeats_uses_lenth(written):
    data = _study(levels=(-1.0, 1.0))
    factors = ["Température", "Pression", "Temps"]
    terms = [term for size in (1, 2, 3) for term in itertools.combinations(factors, size)]
    _report(data, config=AnalysisConfig(terms=terms))
    _check_order(written)
    assert any("méthode de Lenth" in text for text in written["texts"])


def test_simulation_shows_no_p_value(written):
    _report(_study(), config=AnalysisConfig(include_quadratic=True, deterministic=True))
    _check_order(written)
    assert "p" not in written["texts"] and "F" not in written["texts"]


def test_categories_two_responses_and_awkward_names(written):
    data = _study().rename(columns={"Temps": "Matière <A> & B"})
    data["Matière <A> & B"] = data["Matière <A> & B"].map({-1.0: "PP", 0.0: "ABS", 1.0: "PA6 & fibres"})
    data["Masse η"] = data["Température"] + np.random.default_rng(2).normal(0, 0.1, len(data))
    pdf = _report(
        data,
        ("Retrait", "Masse η"),
        factors=["Température", "Pression", "Matière <A> & B"],
        categorical=["Matière <A> & B"],
        goals=[ResponseGoal("Retrait", "target", 10, 18, 30), ResponseGoal("Masse η", "maximize", -2, 1, 2)],
    )
    assert pdf.startswith(b"%PDF")
    assert sum(text.startswith("Réponse étudiée") for text in written["texts"]) == 2


def test_factor_left_on_one_setting(written):
    data = _study()
    data["Temps"] = 5.0
    _report(data, goals=[ResponseGoal("Retrait", "minimize", 0, 14, 30)])
    _check_order(written)


def test_report_before_any_analysis():
    pdf = build_pdf_report(
        project_name="Vide", design=_study(), models={}, diagnostics={}, design_metadata={}
    )
    assert pdf.startswith(b"%PDF")


def test_pareto_agrees_with_the_anova():
    data = _study()
    result = fit_doe_model(data, response="Retrait", factors=["Température", "Pression", "Temps"])
    sizes, threshold, _ = effect_sizes(result)
    p_values = result.anova.dropna(subset=["p"]).set_index("Source")["p"]
    for line in sizes.itertuples():
        assert (line.Taille > threshold) == (p_values[line.Terme.replace(" × ", ":")] < 0.05)


def test_ticks_are_round_and_inside():
    assert ticks(0, 1, 5) == (pytest.approx([0, 0.2, 0.4, 0.6, 0.8, 1.0]), 1)
    values, _ = ticks(-3.7, 122.0, 5)
    assert values[0] >= -3.7 and values[-1] <= 122.0


def test_font_covers_the_symbols_used():
    theme = ReportTheme()
    glyphs = pdfmetrics.getFont(theme.font).face.charToGlyph
    assert all(ord(letter) in glyphs for letter in printable("−×²³≤≥→°µηΩα–…•éÉœŒ’\u00a0"))


def test_theme_can_be_replaced(tmp_path):
    from PIL import Image

    logo = tmp_path / "logo.png"
    Image.new("RGB", (40, 40), "#008800").save(logo)
    options = {"config": AnalysisConfig(include_quadratic=True)}
    assert _report(_study(), theme=ReportTheme(primary="#008800", logo=logo), **options).startswith(b"%PDF")
    assert _report(_study(), theme=ReportTheme(logo=None), **options).startswith(b"%PDF")


def test_report_needs_neither_streamlit_nor_plotly():
    code = (
        "import sys; import doe.reporting; "
        "sys.exit(any(name in sys.modules for name in ('streamlit', 'plotly', 'matplotlib')))"
    )
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=False).returncode == 0
