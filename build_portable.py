"""Build an offline Windows folder with the dedicated project environment."""
import argparse
import os
import subprocess
import tempfile
import shutil
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from project import GUIDE_VIDEOS, ROOT


def build(out):
    base = Path(sys.base_prefix)
    packages = Path(sys.prefix) / "Lib/site-packages"
    if sys.platform != "win32" or Path(sys.prefix) != Path(os.environ["LOCALAPPDATA"]) / "BCG586-ASL/venv":
        raise RuntimeError("Build with run.cmd build_portable.py in the project environment")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty folder. Existing files were left intact in {out}")
    copy_app(out)
    runtime = out / "runtime"
    runtime.mkdir(parents=True, exist_ok=False)
    for name in ("python.exe", "LICENSE.txt"):
        shutil.copy2(base / name, runtime)
    for file in base.glob("*.dll"):
        shutil.copy2(file, runtime)
    # Exclude developer tools, test fixtures and remnants of earlier packaging and speech libraries.
    excluded = (
        "site-packages", "__pycache__", "*.pyc", "include", "*.whl", "tests",
        "idlelib", "ensurepip", "turtledemo", "pip", "pip-*.dist-info", "PyWin32.chm",
        "PyInstaller", "pyinstaller-*.dist-info", "_pyinstaller_hooks_contrib", "pyinstaller_hooks_contrib-*",
        "altgraph", "altgraph-*.dist-info", "pefile.py", "peutils.py", "ordlookup", "pefile-*.dist-info",
        "win32ctypes", "pywin32_ctypes-*.dist-info", "pyttsx3", "pyttsx3-*.dist-info",
        "comtypes", "comtypes-*.dist-info", "pypiwin32-*.dist-info",
    )
    # Python's own test suite is optional. TensorFlow exposes "test" as a public module.
    for name in ("Lib", "DLLs", "tcl"):
        shutil.copytree(base / name, runtime / name, ignore=shutil.ignore_patterns(*excluded, "test"))
    shutil.copytree(packages, runtime / "Lib/site-packages", ignore=shutil.ignore_patterns(*excluded))
    subprocess.run([str(out / "Sign Language.exe"), "--check"], cwd=out, check=True, timeout=120)


def copy_app(out):
    files = (
        "app.py", "camera_preview.py", "cameras.py", "continuous.py", "features.py", "interface.py",
        "preferences.py", "project.py", "recognition.py", "sign_guide.py", "speech.py",
        "webcam_test.py", "workspace.py", "models/public_signs.keras",
        "speech.ico", "Sign Language.exe", "README.md",
        "training/__init__.py", "training/dataset.py", "training/dialog.py",
        "training/train_model.py", "training/train_public_model.py", "training/update_model.py",
        "assets/sign-guide/CREDITS.txt", "assets/sign-guide/illustrations.npz",
        *(f"assets/sign-guide/{label}.gif" for label in GUIDE_VIDEOS),
    )
    for name in files:
        target = out / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(ROOT / name, target)
    (out / "START HERE.txt").write_text("""Sign Language to Speech | Windows x64

1. Extract the entire ZIP. Keep the folders together.
2. Double-click Sign Language.exe. No Python setup or internet is needed.
3. Choose Continuous, then Start camera. Allow camera access if prompted.
4. Click Capture sign once. Wait for Capturing, then show a thumbs up.
5. Lower your hands between signs. Confirm any suggestions you want to keep.
6. Click Speak to hear the message through an installed Windows voice.
7. Stop capturing pauses recognition. Stop camera releases the webcam.

Open Sign guide to see all 29 signs. Clear or undo text before your next demo.
The webcam and speakers must be available. Close other camera apps if needed.
This copy is for demonstration. Use the original project for training.
""", encoding="utf-8")


def package(destination):
    # Never reuse a staging directory containing previous builds or local samples.
    if destination.exists():
        raise FileExistsError(f"Move the existing ZIP before rebuilding: {destination}")
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
        folder = Path(stage) / "Sign Language"
        build(folder)
        archive = Path(stage) / destination.name
        with ZipFile(archive, "x", ZIP_DEFLATED) as bundle:
            for file in folder.rglob("*"):
                if file.is_file() and "__pycache__" not in file.parts:
                    bundle.write(file, file.relative_to(stage))
        archive.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", action="store_true", help="Build a fresh Windows ZIP for sharing")
    args = parser.parse_args()
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    output = results / ("Sign Language Windows.zip" if args.zip else "portable")
    if args.zip:
        package(output)
    else:
        build(output)
    print(output)
