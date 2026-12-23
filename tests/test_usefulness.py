"""Écart qui compte : distinguer un effet démontré d'un effet assez grand pour l'atelier."""

from itertools import product

import numpy as np
import pandas as pd
import pytest
from test_advisor import measure, settings

from doe import (
    AnalysisConfig,
    FactorSpec,
    StudyNeeds,
    advise_plan,
    compute_diagnostics,
    conclude,
    fit_doe_model,
)
from doe.conclusions import RELIABLE, UNUSABLE
from doe.designs import code_physical
from doe.usefulness import EXCLUDED, OPEN, TOO_SMALL, USEFUL, effect_size, judge


def study(count=3, goal="regler", **needs):
    factors = settings(count)
    return factors, advise_plan(factors, StudyNeeds(goal=goal, **needs))


def judge_all(result, useful):
    return conclude(result, compute_diagnostics(result), unit="g", useful=useful)


def test_threshold_separates_proved_from_useful():
    factors, advice = study()
    result, plain = measure(advice, factors, lambda d: 50 + 5 * d["R1"] + 0.5 * d["R2"], noise=0.05)
    found = judge_all(result, 3.0)
    verdicts = {size.factor: size.verdict for size in found.sizes}
    assert verdicts == {"R1": USEFUL, "R2": TOO_SMALL, "R3": EXCLUDED}
    # Le seuil ne change jamais ce qui est démontré.
    assert found.demonstrated == plain.demonstrated and found.ranking == plain.ranking
    small = next(text for text in found.findings if text.startswith("R2"))
    assert "réel, mais trop faible pour compter" in small and "sous votre seuil de 3 g" in small
    assert "Aucun effet utile pour : R3" in found.unseen[0]


def test_noisy_study_does_not_rule_out_a_useful_effect():
    factors, advice = study()
    result, _ = measure(advice, factors, lambda d: 50 + 20 * d["R1"], noise=4)
    found = judge_all(result, 1.0)
    assert {size.verdict for size in found.sizes if not size.demonstrated} == {OPEN}
    assert "n'est pas exclu" in found.unseen[0]


def test_precise_study_without_effect_is_a_real_conclusion():
    factors, advice = study()
    result, plain = measure(advice, factors, lambda d: 50 + 0 * d["R1"], noise=0.05, seed=3)
    assert not plain.ranking and plain.confidence == UNUSABLE
    found = judge_all(result, 1.0)
    assert found.confidence == RELIABLE
    assert "d'au moins 1 g" in found.findings[0]


def test_only_small_effects_change_the_next_step():
    factors, advice = study()
    result, _ = measure(advice, factors, lambda d: 50 + 0.5 * d["R1"], noise=0.05)
    assert "moins chers" in judge_all(result, 5.0).next_step


def test_interacting_factor_is_judged_where_it_acts_most():
    """R2 n'a pas d'effet moyen, mais il change la réponse de 8 g quand R1 est au bord."""
    factors, advice = study()
    result, _ = measure(advice, factors, lambda d: 50 + 4 * d["R1"] * d["R2"], noise=0.05)
    found = judge_all(result, 3.0)
    size = next(item for item in found.sizes if item.factor == "R2")
    assert size.verdict == USEFUL and size.size == pytest.approx(8, abs=0.3)


def test_screening_that_mixes_effects_never_excludes_one():
    factors, advice = study(7, goal="comprendre", maximum_runs=8)
    result, _ = measure(advice, factors, lambda d: 50 + 5 * d["R1"], noise=0.05)
    assert EXCLUDED not in {size.verdict for size in judge_all(result, 3.0).sizes}


def test_category_effect_is_averaged_over_the_others():
    factors = [*settings(2), FactorSpec("Matière", kind="categorical", low="PP", high="PA", levels=["PP", "PA"])]
    advice = advise_plan(factors, StudyNeeds(goal="comprendre"))
    result, _ = measure(
        advice, factors, lambda d: 50 + 5 * d["R1"] + 3 * (d["Matière"] == "PA"), noise=0.02
    )
    sizes = {size.factor: size.size for size in judge_all(result, 1.0).sizes}
    assert sizes["Matière"] == pytest.approx(3, abs=0.2)
    assert sizes["R1"] == pytest.approx(10, abs=0.2)


def sizes_over_studies(effect, count=150):
    """Même plan refait ``count`` fois, avec un hasard différent."""
    factors, advice = study(goal="comprendre")
    data = code_physical(advice.best.design.design, factors)
    random = np.random.default_rng(7)
    for _ in range(count):
        data["Masse"] = 50 + effect / 2 * data["R1"] + random.normal(0, 1, len(data))
        yield fit_doe_model(
            data, response="Masse", factors=["R1", "R2", "R3"], config=advice.best.config, model_units="coded"
        )


def test_interval_holds_the_true_effect_as_often_as_announced():
    sizes = [effect_size(result, "R1", {("R1",)}) for result in sizes_over_studies(6)]
    assert 0.90 <= np.mean([size.low <= 6 <= size.high for size in sizes]) <= 0.99


def test_useful_effect_is_rarely_ruled_out():
    """Un vrai effet égal au seuil ne doit être écarté que dans 2,5 % des études environ."""
    sizes = [effect_size(result, "R1", set()) for result in sizes_over_studies(2)]
    assert np.mean([judge(size, 2.0) == EXCLUDED for size in sizes]) <= 0.06


@pytest.mark.parametrize("useful", [0, -1, float("nan")])
def test_threshold_must_be_positive(useful):
    factors, advice = study()
    result, _ = measure(advice, factors, lambda d: 50 + 5 * d["R1"])
    with pytest.raises(ValueError, match="plus grand que 0"):
        judge_all(result, useful)


def test_simulation_has_sizes_without_chance():
    factors, advice = study(simulation=True)
    result, _ = measure(advice, factors, lambda d: 50 + 5 * d["R1"] + 0.1 * d["R2"], noise=0)
    verdicts = {size.factor: size.verdict for size in judge_all(result, 1.0).sizes}
    assert verdicts["R1"] == USEFUL and verdicts["R2"] in {TOO_SMALL, EXCLUDED}


def fitted(data, factors, **config):
    result = fit_doe_model(
        data, response="Masse", factors=factors, config=AnalysisConfig(**config), model_units="coded"
    )
    return result, conclude(result, compute_diagnostics(result))


def two_levels(count, repeats=1):
    grid = np.array(list(product([-1.0, 1.0], repeat=count)))
    return pd.DataFrame(np.tile(grid, (repeats, 1)), columns=[f"R{index + 1}" for index in range(count)])


def test_too_few_runs_is_not_called_normal_variation():
    data = two_levels(2)
    data["Masse"] = [10, 14.0, 11.2, 14.2]
    _, found = fitted(data, ["R1", "R2"], include_interactions=False)
    assert not found.ranking
    assert "Trop peu d'essais pour trancher" in found.confidence_reasons[0]
    assert found.next_step.startswith("Répétez")


def test_undemonstrated_lead_is_named_as_such():
    data = two_levels(2)
    data["Masse"] = [10, 14.0, 11.2, 14.2]
    _, found = fitted(data, ["R1", "R2"], include_interactions=False)
    assert "R2" in found.findings[1] and "pas démontré" in found.findings[1]


def test_pairs_already_in_the_model_raise_no_doubt():
    data = two_levels(3, 2).iloc[:-1]
    data["Masse"] = 50 + 5 * data["R1"] + np.random.default_rng(1).normal(0, 0.3, len(data))
    _, found = fitted(data, ["R1", "R2", "R3"], include_interactions=True)
    assert not any("n'interagissent pas" in text for text in found.confidence_reasons)


def test_confounded_factor_is_never_called_without_effect():
    data = two_levels(2, 3)
    data["R3"] = data["R1"]
    data["Masse"] = 50 + 5 * data["R1"] + np.random.default_rng(1).normal(0, 0.3, len(data))
    _, found = fitted(data, ["R1", "R2", "R3"], include_interactions=False)
    assert "R3" not in found.not_seen
    assert any("Impossible à juger" in text and "R3" in text for text in found.unseen)


@pytest.mark.parametrize(("size", "holds"), [(6, True), (1, False)])
def test_suspect_value_says_whether_the_conclusion_depends_on_it(size, holds):
    data = two_levels(3, 3)
    data["Masse"] = 50 + size * data["R1"] + np.random.default_rng(1).normal(0, 0.3, len(data))
    data.loc[0, "Masse"] += 12
    _, found = fitted(data, ["R1", "R2", "R3"], include_interactions=False)
    assert "s'écarte nettement" in found.confidence_reasons[0]
    assert ("ne dépend pas" in found.confidence_reasons[1]) == holds
