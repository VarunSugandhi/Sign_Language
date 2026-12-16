"""Build an offline Windows folder with the dedicated project environment."""
import os
import shutil
import sys
from pathlib import Path

from project import ROOT


def build():
    base = Path(sys.base_prefix)
    packages = Path(sys.prefix) / "Lib/site-packages"
    if sys.platform != "win32" or Path(sys.prefix) != Path(os.environ["LOCALAPPDATA"]) / "BCG586-ASL/venv":
        raise RuntimeError("Build with run.cmd build_portable.py in the project environment")
    out = ROOT / "results/portable"
    runtime = out / "runtime"
    runtime.mkdir(parents=True, exist_ok=False)
    for name in ("python.exe", "LICENSE.txt"):
        shutil.copy2(base / name, runtime)
    for file in base.glob("*.dll"):
        shutil.copy2(file, runtime)
    skip = shutil.ignore_patterns("site-packages", "__pycache__", "*.pyc", "include", "pip", "PyInstaller")
    for name in ("Lib", "DLLs", "tcl"):
        shutil.copytree(base / name, runtime / name, ignore=skip)
    shutil.copytree(packages, runtime / "Lib/site-packages", ignore=skip)
    copy_app(out)
    print(out)


def copy_app(out):
    for pattern in ("app.py", "camera_preview.py", "continuous.py", "features.py", "interface.py",
                    "preferences.py", "project.py", "recognition.py", "sign_guide.py", "speech.py",
                    "webcam_test.py", "workspace.py", "training/*.py", "assets/sign-guide/*.gif",
                    "assets/sign-guide/CREDITS.txt", "assets/sign-guide/illustrations.npz", "models/public_signs.keras",
                    "speech.ico", "Sign Language.exe", "README.md"):
        for file in ROOT.glob(pattern):
            if file.is_file():
                target = out / file.relative_to(ROOT)
                target.parent.mkdir(exist_ok=True, parents=True)
                shutil.copy2(file, target)


if __name__ == "__main__":
    build()
