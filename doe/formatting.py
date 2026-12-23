"""Écrire une mesure avec les décimales qui ont un sens."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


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


def measure_text(value: float, digits: int) -> str:
    """``value`` avec ``digits`` décimales, ou en notation scientifique quand elle serait illisible."""
    if digits > 6 or abs(value) >= 1e6:
        text = f"{value:.4g}"
    else:
        text = f"{value:.{digits}f}"
        if float(text) == 0:
            text = text.removeprefix("-")
    return text.replace(".", ",").replace("-", "−")
