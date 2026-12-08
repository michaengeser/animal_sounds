"""Build a Windows x64 portable release from the pinned game environment."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

from animal_sounds import REFERENCE_ANIMALS


ROOT = Path(__file__).resolve().parent
BUILD = ROOT / ".release-build"
DIST = ROOT / "release"
APP = DIST / "Animal Sounds"
SOURCE = DIST / "github-source"
SOURCE_FILES = (
    ".gitignore", "README.md", "environment.yaml", "animal_sounds.py", "animal_sounds_2.py",
    "party_game.py", "party_results.py", "public_game.py", "build_windows.py",
)


def stage_source():
    SOURCE.mkdir(parents=True, exist_ok=True)
    paths = [ROOT / f"{animal}.mp4" for animal in REFERENCE_ANIMALS]
    paths.extend(ROOT / name for name in (*SOURCE_FILES, "seed-scores.json"))
    for path in paths:
        if not path.resolve().is_relative_to(ROOT) or not path.is_file():
            raise SystemExit(f"Missing workspace release input: {path.name}")
        shutil.copy2(path, SOURCE / path.name)


def main():
    if sys.platform != "win32":
        raise SystemExit("Build this release on Windows.")
    if APP.exists():
        raise SystemExit("Move the existing release/Animal Sounds folder before building again.")
    stage_source()
    inputs = [ROOT / f"{animal}.mp4" for animal in REFERENCE_ANIMALS]
    inputs.extend(ROOT / name for name in ("seed-scores.json", "README.md"))
    for path in inputs:
        if not path.resolve().is_relative_to(ROOT) or not path.is_file():
            raise SystemExit(f"Missing workspace release input: {path.name}")
    BUILD.mkdir(exist_ok=True)
    os.environ["PYINSTALLER_CONFIG_DIR"] = str(BUILD / "config")
    subprocess.run([
        sys.executable, "-m", "PyInstaller", "--onedir", "--name", APP.name,
        "--distpath", str(DIST), "--workpath", str(BUILD / "work"),
        "--specpath", str(BUILD), "--noconfirm",
        "--collect-all", "imageio_ffmpeg", "--collect-all", "_sounddevice_data",
        "--collect-data", "tensorflow_hub", "--collect-data", "tf_keras",
        "--hidden-import", "pkg_resources", "--hidden-import", "tf_keras",
        "--hidden-import", "backports.tarfile",
        str(ROOT / "public_game.py"),
    ], cwd=ROOT, check=True)
    for path in inputs:
        shutil.copy2(path, APP / path.name)
    for filename, mode in (("Play Animal Match.cmd", "animals"), ("Play Player Rivals.cmd", "rivals"),
                           ("Check setup.cmd", "check")):
        (APP / filename).write_text(
            f'@echo off\n"%~dp0Animal Sounds.exe" {mode}\nif errorlevel 1 pause\n', encoding="ascii"
        )
    subprocess.run([str(APP / "Animal Sounds.exe"), "--help"], cwd=APP, check=True)
    shutil.make_archive(str(DIST / "Animal-Sounds-Windows-x64"), "zip", root_dir=DIST, base_dir=APP.name)
    print(f"Portable build: {APP}")


if __name__ == "__main__":
    main()
