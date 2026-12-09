"""Build a Windows x64 portable release from the pinned game environment."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

from public_game import load_lineup


ROOT = Path(__file__).resolve().parent
BUILD = ROOT / ".release-build"
DIST = ROOT / "release"
APP = DIST / "Animal Sounds"
SOURCE = DIST / "github-source"
LAUNCHERS = ("Play Animal Match.cmd", "Play Player Rivals.cmd", "Check setup.cmd", "Run Animal Sounds.cmd")
SOURCE_FILES = (
    ".gitignore", "README.md", "environment.yaml", "animal_sounds.py", "animal_sounds_2.py",
    "party_game.py", "party_results.py", "public_game.py", "build_windows.py", "animals.json", *LAUNCHERS,
)


def stage_source():
    SOURCE.mkdir(parents=True, exist_ok=True)
    paths = list(load_lineup()[2].values())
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
    inputs = list(load_lineup()[2].values())
    inputs.extend(ROOT / name for name in ("seed-scores.json", "README.md", "animals.json", *LAUNCHERS))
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
    subprocess.run([str(APP / "Animal Sounds.exe"), "--help"], cwd=APP, check=True)
    shutil.make_archive(str(DIST / "Animal-Sounds-Windows-x64"), "zip", root_dir=DIST, base_dir=APP.name)
    print(f"Portable build: {APP}")


if __name__ == "__main__":
    main()
