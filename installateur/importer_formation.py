"""Range les leçons de formation dans le logiciel, prêtes à s'ouvrir sans Internet.

Usage : python installateur/importer_formation.py DOSSIER
Chaque leçon « niveau-N-….html » est une page autonome. Ses images, son style et son script sont sortis dans
des fichiers à part : le logiciel refuse les scripts écrits dans une page.
"""

import base64
import hashlib
import re
import shutil
import sys
from pathlib import Path

TARGET = Path(__file__).parents[1] / "logiciel" / "web" / "formation"


def convert(page: str, level: str, target: Path) -> None:
    def picture(match: re.Match[str]) -> str:
        content = base64.b64decode(match[2])
        name = f"{hashlib.sha256(content).hexdigest()[:12]}.{match[1]}"
        (target / name).write_bytes(content)
        return name

    page = re.sub(r"data:image/(webp|png|jpeg);base64,([A-Za-z0-9+/=]+)", picture, page)
    page = re.sub(r'<link[^>]+fonts\.googleapis\.com[^>]*>', '<link rel="stylesheet" href="../polices.css">', page)
    page = re.sub(r'<meta name="claude:[^>]*>\s*', "", page)
    # Le logiciel n'a pas de mode sombre : la leçon reste claire comme lui.
    page = page.replace("<html ", '<html data-theme="light" ', 1)
    for tag, suffix, link in (
        ("style", "css", '<link rel="stylesheet" href="{}">'),
        ("script", "js", '<script src="{}"></script>'),
    ):
        parts = re.findall(rf"<{tag}>(.*?)</{tag}>", page, re.DOTALL)
        if len(parts) != 1:
            raise SystemExit(f"Niveau {level} : une seule balise {tag} est attendue, {len(parts)} trouvées.")
        name = f"niveau-{level}.{suffix}"
        (target / name).write_text(parts[0].strip() + "\n", encoding="utf-8")
        page = page.replace(f"<{tag}>{parts[0]}</{tag}>", link.format(name))
    if outside := re.findall(r"https?://[^\s\"'<>)]+", page):
        raise SystemExit(f"Niveau {level} : la leçon dépend encore d'Internet ({outside[0]}).")
    (target / f"niveau-{level}.html").write_text(page, encoding="utf-8")


def main() -> None:
    lessons = sorted(Path(sys.argv[1]).glob("niveau-*.html"))
    if not lessons:
        raise SystemExit("Aucune leçon « niveau-N-….html » dans ce dossier.")
    shutil.rmtree(TARGET, ignore_errors=True)
    TARGET.mkdir(parents=True)
    for lesson in lessons:
        convert(lesson.read_text(encoding="utf-8"), lesson.name.split("-")[1], TARGET)
    print(f"{len(lessons)} leçons rangées dans {TARGET}")


if __name__ == "__main__":
    main()
