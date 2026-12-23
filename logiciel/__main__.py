"""Démarrage du logiciel : une fenêtre Windows, sans navigateur ni Internet."""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import sys
import time
from logging.handlers import RotatingFileHandler

from logiciel import VERSION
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
    server, address = start(library, options.sans_fenetre or 0)
    if options.sans_fenetre is not None:
        # Une application Windows sans console n'a pas de sortie : l'adresse va aussi dans un fichier.
        (library.folder / "adresse.txt").write_text(address, encoding="utf-8")
        if sys.stdout is not None:
            print(address, flush=True)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            return 0
    import webview

    webview.create_window(
        "Plan d'Expérience", address, width=1360, height=860, min_size=(900, 620), text_select=True
    )
    webview.start()
    server.shutdown()
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
