"""La fenêtre Windows du logiciel, et ce qu'il faut autour."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

TITLE = "Plan d'Expérience"
# Aussi utilisé par l'installateur, pour demander de fermer le logiciel avant une mise à jour.
MUTEX = "PlanExperienceTisserand"
WEBVIEW2 = r"Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
_kept_open: list[object] = []


def message(text: str) -> None:
    if os.name == "nt":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, TITLE, 0x40)
    elif sys.stderr is not None:
        print(text, file=sys.stderr)


def already_open() -> bool:
    """Vrai si le logiciel tourne déjà. Sa fenêtre passe alors devant : deux copies s'écraseraient."""
    if os.name != "nt":
        return False
    import ctypes

    kernel, user = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.windll.user32
    kernel.CreateMutexW.restype = ctypes.c_void_p
    handle = kernel.CreateMutexW(None, False, MUTEX)
    if ctypes.get_last_error() != 183:  # ERROR_ALREADY_EXISTS
        _kept_open.append(handle)
        return False
    user.FindWindowW.restype = ctypes.c_void_p
    window = user.FindWindowW(None, TITLE)
    if window:
        user.ShowWindow(ctypes.c_void_p(window), 9)
        user.SetForegroundWindow(ctypes.c_void_p(window))
    return True


def has_webview2() -> bool:
    if os.name != "nt":
        return True
    import winreg

    places = [
        (winreg.HKEY_LOCAL_MACHINE, "SOFTWARE\\WOW6432Node\\" + WEBVIEW2),
        (winreg.HKEY_LOCAL_MACHINE, "SOFTWARE\\" + WEBVIEW2),
        (winreg.HKEY_CURRENT_USER, "Software\\" + WEBVIEW2),
    ]
    for root, path in places:
        try:
            with winreg.OpenKey(root, path) as key:
                version = str(winreg.QueryValueEx(key, "pv")[0])
        except OSError:
            continue
        if version not in {"", "0.0.0.0"}:
            return True
    return False


def show(address: str) -> None:
    """Affiche les écrans et attend la fermeture."""
    if not has_webview2():
        _show_in_edge(address)
        return
    import webview

    webview.settings["ALLOW_DOWNLOADS"] = True
    if port := os.environ.get("PLAN_EXPERIENCE_CONTROLE"):  # Essais automatiques seulement.
        webview.settings["REMOTE_DEBUGGING_PORT"] = int(port)
    webview.create_window(TITLE, address, width=1360, height=860, min_size=(900, 620), text_select=True)
    webview.start()


def _show_in_edge(address: str) -> None:
    """Sans le composant WebView2, rare sur un vieux Windows 10, Edge affiche les mêmes écrans."""
    folders = [os.environ.get(name, "") for name in ("ProgramFiles(x86)", "ProgramFiles")]
    known = [os.path.join(folder, r"Microsoft\Edge\Application\msedge.exe") for folder in folders if folder]
    edge = next((path for path in known if os.path.exists(path)), shutil.which("msedge"))
    if edge:
        subprocess.Popen([edge, f"--app={address}"])
    else:
        import webbrowser

        webbrowser.open(address)
    message("Le logiciel est ouvert dans une autre fenêtre. Cliquez sur OK seulement quand vous avez fini.")
