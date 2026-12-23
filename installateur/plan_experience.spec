# Construction : pyinstaller installateur/plan_experience.spec
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules
from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct, VSVersionInfo,
)

ROOT = Path(SPECPATH).parent
sys.path.insert(0, str(ROOT))
from logiciel import VERSION

numbers = tuple(int(part) for part in VERSION.split(".")) + (0,)
info = VSVersionInfo(
    ffi=FixedFileInfo(filevers=numbers, prodvers=numbers),
    kids=[
        StringFileInfo([StringTable("040C04B0", [
            StringStruct("FileDescription", "Plan d'Expérience"),
            StringStruct("ProductName", "Plan d'Expérience"),
            StringStruct("FileVersion", VERSION),
            StringStruct("ProductVersion", VERSION),
        ])]),
        VarFileInfo([VarStruct("Translation", [0x040C, 1200])]),
    ],
)
analysis = Analysis(
    [str(ROOT / "installateur" / "lancer.py")],
    pathex=[str(ROOT)],
    datas=[
        (str(ROOT / "logiciel" / "web"), "logiciel/web"),
        (str(ROOT / "logiciel" / "exemples"), "logiciel/exemples"),
        (str(ROOT / "logiciel" / "mini-cours.json"), "logiciel"),
        (str(ROOT / "doe" / "ressources"), "doe/ressources"),
        *collect_data_files("plotly", includes=["package_data/*", "validators/*.json"]),
    ],
    hiddenimports=[*collect_submodules("doe"), *collect_submodules("logiciel")],
    excludes=["streamlit", "tkinter", "matplotlib", "pytest", "IPython", "pyarrow", "kaleido", "playwright"],
)
archive = PYZ(analysis.pure)
program = EXE(
    archive, analysis.scripts, exclude_binaries=True, name="PlanExperience", console=False,
    icon=str(ROOT / "installateur" / "logo.ico"), version=info, upx=False,
)
COLLECT(program, analysis.binaries, analysis.datas, name="PlanExperience", upx=False)
