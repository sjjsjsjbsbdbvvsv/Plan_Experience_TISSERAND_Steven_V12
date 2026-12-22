"""Import des résultats et sauvegarde automatique des projets."""

from __future__ import annotations

import io
import os
import re
import secrets
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OBSERVATION_COLUMN = "Observation atelier"
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{16,64}")


def to_numeric(series: pd.Series) -> pd.Series:
    """Convertit en nombres en acceptant la virgule décimale. Refuse un texte illisible."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    text = series.astype("string").str.strip().str.replace(r"[\s\u00a0\u202f]", "", regex=True)
    text = text.str.replace(",", ".", regex=False).replace("", pd.NA)
    numeric = pd.to_numeric(text, errors="coerce")
    unreadable = text.notna() & numeric.isna()
    if unreadable.any():
        raise ValueError(
            f"Valeur illisible dans la colonne « {series.name} » : {series[unreadable].iloc[0]}"
        )
    return numeric.astype(float)


def read_results_file(content: bytes, filename: str) -> pd.DataFrame:
    """Lit un fichier Excel ou CSV, y compris un CSV français (point-virgule, virgule)."""
    if not filename.lower().endswith(".csv"):
        return pd.read_excel(io.BytesIO(content))
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp1252")
    header = text.split("\n", 1)[0]
    separator = max([";", "\t", ","], key=header.count)
    return pd.read_csv(io.StringIO(text), sep=separator)


def merge_imported_results(
    plan: pd.DataFrame,
    imported: pd.DataFrame,
    *,
    factors: list[str],
    responses: list[str],
) -> pd.DataFrame:
    """Reporte les mesures importées sur les bons essais, quel que soit l'ordre du fichier.

    Seules les réponses et les observations sont importées. Une cellule vide du fichier
    n'efface pas une mesure déjà saisie.
    """
    key = next(
        (name for name in ("StdOrder", "RunOrder") if name in imported and name in plan), None
    )
    if key is None:
        raise ValueError(
            "Le fichier doit contenir la colonne StdOrder ou RunOrder pour retrouver chaque essai."
        )
    keys = to_numeric(imported[key])
    if keys.isna().any() or keys.duplicated().any():
        raise ValueError(f"La colonne {key} contient des numéros vides ou en double.")
    if not keys.isin(plan[key]).all():
        raise ValueError("Le fichier contient des essais qui n'existent pas dans le plan actif.")
    present = [name for name in [*responses, OBSERVATION_COLUMN] if name in imported]
    if not any(name in responses for name in present):
        raise ValueError(f"Aucune réponse du projet dans le fichier ({', '.join(responses)}).")

    merged = plan.copy()
    position = {value: index for index, value in zip(plan.index, plan[key])}
    rows = [position[value] for value in keys]
    for factor in factors:
        if factor not in imported:
            continue
        expected = plan.loc[rows, factor]
        if pd.api.types.is_numeric_dtype(expected):
            same = np.isclose(to_numeric(imported[factor]), expected.astype(float), rtol=1e-4)
        else:
            same = imported[factor].astype(str).to_numpy() == expected.astype(str).to_numpy()
        if not np.all(same):
            raise ValueError(
                f"Les réglages de « {factor} » diffèrent du plan actif : "
                "ce fichier vient probablement d'un autre plan."
            )
    for name in present:
        values = to_numeric(imported[name]) if name in responses else imported[name]
        for row, value in zip(rows, values):
            if pd.notna(value):
                merged.loc[row, name] = value
    return merged


def apply_edits(
    latest: pd.DataFrame, before: pd.DataFrame, after: pd.DataFrame, columns: list[str]
) -> pd.DataFrame:
    """Reporte sur ``latest`` les seules cellules modifiées entre ``before`` et ``after``."""
    result = latest.copy()
    for name in columns:
        old, new = before[name], after[name]
        changed = ~((old == new) | (old.isna() & new.isna()))
        result.loc[changed.to_numpy(dtype=bool), name] = new[changed].to_numpy()
    return result


def new_token() -> str:
    return secrets.token_urlsafe(16)


def save_directory() -> Path:
    return Path(os.environ.get("DOE_SAVE_DIR", Path(__file__).resolve().parents[1] / "sauvegardes"))


def _project_path(token: Any) -> Path:
    if not isinstance(token, str) or not _TOKEN_PATTERN.fullmatch(token):
        raise ValueError("Adresse de projet invalide.")
    return save_directory() / f"{token}.json"


def write_project(token: str, content: bytes) -> None:
    """Écrit le projet en une seule fois : une coupure ne laisse pas un fichier tronqué."""
    path = _project_path(token)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(content)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def read_project(token: str) -> bytes | None:
    path = _project_path(token)
    return path.read_bytes() if path.exists() else None
