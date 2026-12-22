import numpy as np
import pandas as pd
import pytest

from doe.storage import (
    apply_edits,
    merge_imported_results,
    new_token,
    read_project,
    read_results_file,
    write_project,
)


@pytest.fixture
def plan():
    return pd.DataFrame(
        {
            "StdOrder": [3, 1, 2],
            "RunOrder": [1, 2, 3],
            "A": [50.0, 30.0, 40.0],
            "Y": [np.nan, np.nan, np.nan],
            "Observation atelier": ["", "", ""],
        }
    )


def merge(plan, imported):
    return merge_imported_results(plan, imported, factors=["A"], responses=["Y"])


def test_import_follows_run_number_not_line_position(plan):
    imported = pd.DataFrame({"StdOrder": [1, 2, 3], "A": [30, 40, 50], "Y": [10.0, 20.0, 30.0]})
    assert merge(plan, imported)["Y"].tolist() == [30.0, 10.0, 20.0]


def test_french_csv_is_read(plan):
    content = "StdOrder;A;Y\n1;30,0;10,5\n3;50,0;30,25\n".encode("cp1252")
    merged = merge(plan, read_results_file(content, "essais.csv"))
    assert merged["Y"].tolist()[:2] == [30.25, 10.5]
    assert np.isnan(merged["Y"].iloc[2])


@pytest.mark.parametrize(
    ("imported", "message"),
    [
        ({"Y": [1.0]}, "StdOrder ou RunOrder"),
        ({"StdOrder": [1, 1], "Y": [1.0, 2.0]}, "en double"),
        ({"StdOrder": [9], "Y": [1.0]}, "n'existent pas"),
        ({"StdOrder": [1], "Z": [1.0]}, "Aucune réponse"),
        ({"StdOrder": [1], "A": [99], "Y": [1.0]}, "autre plan"),
        ({"StdOrder": [1], "Y": ["douze"]}, "illisible"),
    ],
)
def test_doubtful_import_is_refused(plan, imported, message):
    with pytest.raises(ValueError, match=message):
        merge(plan, pd.DataFrame(imported))


def test_edits_keep_measurements_saved_on_another_device(plan):
    latest = plan.assign(Y=[1.0, np.nan, np.nan])
    edited = plan.assign(Y=[np.nan, 2.0, np.nan])
    merged = apply_edits(latest, plan, edited, ["Y"])
    assert merged["Y"].tolist()[:2] == [1.0, 2.0]


def test_project_round_trip_and_address_check(tmp_path, monkeypatch):
    monkeypatch.setenv("DOE_SAVE_DIR", str(tmp_path))
    token = new_token()
    assert read_project(token) is None
    write_project(token, b"{}")
    assert read_project(token) == b"{}"
    with pytest.raises(ValueError, match="Adresse"):
        read_project("../../etc/passwd")
