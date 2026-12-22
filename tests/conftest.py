import pytest


@pytest.fixture(autouse=True)
def isolated_saves(tmp_path, monkeypatch):
    monkeypatch.setenv("DOE_SAVE_DIR", str(tmp_path / "sauvegardes"))
