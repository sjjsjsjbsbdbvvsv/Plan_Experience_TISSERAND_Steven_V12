"""Écrire une mesure avec les décimales qui ont un sens."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

_FOR_SIMULATION = (
    (r"\b(l|d|qu)['’]essai\b", {"l": "le calcul", "d": "de calcul", "qu": "que calcul"}),
    (r"\bd['’]essais\b", "de calculs"),
    (r"\bcet essai\b", "ce calcul"),
    (r"\bun nouvel essai\b", "un nouveau calcul"),
    (r"\bnouvel essai\b", "nouveau calcul"),
    (r"\bessai", "calcul"),
)


def simulation_words(text: str) -> str:
    """Remplace « essai » par « calcul » : une simulation n'a ni pièce ni machine."""

    def keep_case(match: re.Match[str], new: Any) -> str:
        found = match.group(0)
        word = new[match.group(1).lower()] if isinstance(new, dict) else new
        return word[0].upper() + word[1:] if found[0].isupper() else word

    for pattern, new in _FOR_SIMULATION:
        text = re.sub(pattern, lambda match, new=new: keep_case(match, new), text, flags=re.IGNORECASE)
    return text


def useful_digits(values: Any) -> int:
    """Décimales qui ont un sens : pas plus fines que la mesure, ni que le millième de son étendue."""
    known = np.asarray(pd.Series(values).dropna(), dtype=float)
    if not known.size:
        return 0
    written = max(len(np.format_float_positional(value, trim="-").partition(".")[2]) for value in known)
    spread = float(np.ptp(known))
    if spread <= 0:
        return written
    return max(0, min(written, 2 - int(np.floor(np.log10(spread)))))


def distinct_digits(low: float, high: float, digits: int) -> int:
    """Décimales qui séparent deux bornes proches : « entre 23 et 23 » ne dit rien."""
    while digits < 6 and low < high and measure_text(low, digits) == measure_text(high, digits):
        digits += 1
    return digits


def measure_text(value: float, digits: int) -> str:
    """``value`` avec ``digits`` décimales, ou en notation scientifique quand elle serait illisible."""
    if digits > 6 or abs(value) >= 1e6:
        text = f"{value:.4g}"
    else:
        text = f"{value:.{digits}f}"
        if float(text) == 0:
            text = text.removeprefix("-")
    return text.replace(".", ",").replace("-", "−")


def gap_unit(unit: str) -> str:
    """Unité d'un écart : passer de 424 % à 98 %, c'est perdre 326 points, pas 326 %."""
    return "points" if unit.strip() == "%" else unit
