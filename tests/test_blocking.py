import numpy as np
import pytest

from doe.blocking import block_confounding
from doe.designs import (
    FactorSpec,
    box_behnken_design,
    central_composite_design,
    full_factorial,
    replicate_design,
    taguchi_design,
)


def factors(count):
    return [FactorSpec(f"X{i + 1}", low=0.0, high=10.0) for i in range(count)]


def confounding(result):
    names = [name for name in result.coded_design if name.startswith("X")]
    table = block_confounding(result.coded_design[names], result.coded_design["Block"])
    return table.set_index("Effet")


@pytest.mark.parametrize("seed", range(20))
def test_two_blocks_do_not_mix_with_effects_of_2_power_4(seed):
    result = full_factorial(factors(4), blocks=2, seed=seed)
    assert confounding(result)["Part_confondue"].max() == 0
    assert result.design["Block"].value_counts().tolist() == [8, 8]


def test_runs_are_grouped_by_block_and_randomized_within():
    result = full_factorial(factors(4), blocks=2, seed=3)
    assert result.design["Block"].is_monotonic_increasing
    assert result.design["RunOrder"].tolist() == list(range(1, 17))
    first = result.design.loc[result.design["Block"] == 1, "StdOrder"]
    assert not first.is_monotonic_increasing


def test_four_blocks_sacrifice_interactions_never_main_effects():
    table = confounding(full_factorial(factors(4), blocks=4))
    assert table.loc[table["Ordre"] == 1, "Part_confondue"].max() == 0
    assert table["Part_confondue"].max() == 1


def test_blocks_receive_whole_replicates():
    result = replicate_design(full_factorial(factors(3), blocks=2), 2)
    assert (result.design.groupby("Replicate")["Block"].nunique() == 1).all()


@pytest.mark.parametrize(
    "result",
    [
        central_composite_design(factors(3), blocks=2),
        box_behnken_design(factors(4), blocks=3),
        taguchi_design(factors(3), "L9", blocks=3),
    ],
)
def test_other_plans_keep_main_effects_separate_from_blocks(result):
    table = confounding(result)
    assert table.loc[table["Ordre"] == 1, "Part_confondue"].max() < 0.001


def test_single_block_keeps_v12_run_order():
    result = full_factorial(factors(4), seed=2026)
    expected = np.random.default_rng(2026).permutation(16) + 1
    assert result.design["StdOrder"].tolist() == expected.tolist()


def test_too_many_blocks_are_refused():
    with pytest.raises(ValueError, match="au moins deux essais"):
        full_factorial(factors(2), blocks=3)


def test_unrandomized_replicates_stay_in_standard_order():
    result = replicate_design(full_factorial(factors(2), randomize=False), 2)
    assert result.design["StdOrder"].tolist() == list(range(1, 9))
