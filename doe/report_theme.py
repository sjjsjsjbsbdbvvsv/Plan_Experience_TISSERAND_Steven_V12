"""Couleurs, logo et polices du rapport PDF, réunis pour être remplacés d'un seul endroit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

_SUBSTITUTES = str.maketrans({"≤": "<=", "≥": ">=", "→": "->", "√": "racine de ", "∅": "Ø"})
RESOURCES = Path(__file__).parent / "ressources"


@dataclass(frozen=True, slots=True)
class ReportTheme:
    """Identité visuelle du rapport. Chaque valeur peut être remplacée séparément.

    ``logo`` accepte une image PNG ou JPEG, ou ``None`` pour un rapport sans logo.
    Les polices doivent être des fichiers TrueType (.ttf).
    """

    brand: str = "#13204a"
    primary: str = "#2563d9"
    accent: str = "#ff7a1a"
    third: str = "#0f9d8f"
    limit: str = "#d02a3a"
    ink: str = "#131a33"
    ink_soft: str = "#4a5573"
    grid: str = "#dfe5f0"
    panel: str = "#f2f6fd"
    muted: str = "#a3adc2"
    ramp: tuple[str, ...] = ("#e6eefc", "#a9c5f7", "#2563d9", "#13204a")
    logo: str | Path | None = RESOURCES / "logo.png"
    font_path: str | Path = RESOURCES / "NotoSans-Regular.ttf"
    bold_path: str | Path = RESOURCES / "NotoSans-Bold.ttf"

    @property
    def font(self) -> str:
        return _registered(self.font_path)

    @property
    def bold(self) -> str:
        return _registered(self.bold_path)

    def shade(self, position: float) -> colors.Color:
        """Couleur de l'échelle continue : 0 pour la plus claire, 1 pour la plus foncée."""
        place = min(max(float(position), 0.0), 1.0) * (len(self.ramp) - 1)
        index = min(int(place), len(self.ramp) - 2)
        return colors.linearlyInterpolatedColor(
            colors.HexColor(self.ramp[index]), colors.HexColor(self.ramp[index + 1]), 0, 1, place - index
        )


def printable(text: str) -> str:
    """Remplace les symboles courants absents de la police, qui s'imprimeraient en carrés vides."""
    return text.translate(_SUBSTITUTES)


def _registered(path: str | Path) -> str:
    name = Path(path).stem
    if name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(name, str(path)))
    return name
