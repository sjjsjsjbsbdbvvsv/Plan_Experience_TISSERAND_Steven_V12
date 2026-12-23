"""Démarrage du logiciel : une fenêtre Windows, sans navigateur ni Internet."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from logging.handlers import RotatingFileHandler

from logiciel import VERSION, fenetre
from logiciel.etude import Library
from logiciel.serveur import start


def _log_to_file(library: Library) -> None:
    try:
        library.folder.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            library.folder / "journal.txt", maxBytes=500_000, backupCount=1, encoding="utf-8"
        )
    except OSError:
        return
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.basicConfig(level=logging.WARNING, handlers=[handler])


def main() -> int:
    parser = argparse.ArgumentParser(prog="Plan d'Expérience")
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument("--sans-fenetre", type=int, metavar="PORT", help="sert les écrans, pour les tests")
    options = parser.parse_args()
    library = Library()
    _log_to_file(library)
    testing = options.sans_fenetre is not None
    if not testing and fenetre.already_open():
        return 0
    server, address = start(library, options.sans_fenetre or 0)
    if testing:
        # Une application Windows sans console n'a pas de sortie : l'adresse va aussi dans un fichier.
        (library.folder / "adresse.txt").write_text(address, encoding="utf-8")
        if sys.stdout is not None:
            print(address, flush=True)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            return 0
    try:
        fenetre.show(address)
    except Exception:
        logging.getLogger("plan_experience").exception("La fenêtre n'a pas pu s'ouvrir")
        fenetre.message(
            "Le logiciel n'a pas pu ouvrir sa fenêtre. Le détail est dans le fichier « journal.txt », "
            f"dans {library.folder}."
        )
        return 1
    finally:
        server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
