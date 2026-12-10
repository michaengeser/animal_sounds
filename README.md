# Animal Sounds for Windows

Imitate animal calls and score how they sound. By default, both games start with Cow practice and then play Fox, Flamingo, Giraffe, Koala, and Lemur. Use Space to advance and Esc to exit.

- **Animal Match** compares each imitation with the animal clips. The correct animal earns two points when ranked first and one when ranked second.
- **Player Rivals** compares your score for the correct animal with previous players. Each round and the final average show your position with up to five players above and five below. The last screen shows the overall top ten.

## Install on Windows x64

Choose the portable build if you have the Windows release ZIP. Use the source installation if you downloaded the repository or want to run the latest code.

### Option A — Portable build

1. If a portable build is attached on the [Releases page](https://github.com/michaengeser/animal_sounds/releases), download `Animal-Sounds-Windows-x64.zip` from its **Assets** section.
2. Right-click the ZIP, select **Extract All**, and choose a writable folder. Open the extracted `Animal Sounds` folder. Keep the executable, `_internal`, launchers, and MP4s together.
3. Double-click `Check setup.cmd` to download and check YAMNet and verify the clips. Then double-click `Play Animal Match.cmd` or `Play Player Rivals.cmd`.

The portable ZIP includes Python and its dependencies. The first model download requires internet access. If the Releases page has no portable ZIP, follow Option B or build it from source.

### Option B — Source checkout

1. Install [Miniconda for Windows x86-64](https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe).
2. On the [repository page](https://github.com/michaengeser/animal_sounds), choose **Code → Download ZIP** and extract it, or clone the repository. Open **Miniconda Prompt** from the Start menu and change to the extracted or cloned folder containing `environment.yaml`:

```cmd
cd /d "C:\path\to\animal_sounds"
dir environment.yaml
```

3. Create the environment once. If `conda env list` already shows `animal-sounds`, use the update command instead.

```cmd
conda env create -f environment.yaml
```

```cmd
conda env update -n animal-sounds -f environment.yaml
```

4. In the same prompt, run `Check setup.cmd`, then launch either game. These commands also work from any terminal where Conda is available, without activating the environment.

```cmd
conda run --no-capture-output -n animal-sounds python public_game.py animals
conda run --no-capture-output -n animal-sounds python public_game.py rivals
```

You can also double-click the launchers if Windows can find Conda. If the launcher says Conda is missing from PATH, use Miniconda Prompt. For a quick configuration check that skips loading YAMNet, run `conda run -n animal-sounds python public_game.py validate`.

### Audio and scores

If capture is blocked, check **Settings → Privacy & security → Microphone → Let desktop apps access your microphone**. If replays are silent, check the selected output device in Windows Sound settings.

The seed leaderboard contains team names and scores. New scores are stored under `player-data` in the game folder, so keep using the same folder for a shared event leaderboard. The game replays microphone audio in memory and saves scores only.

## Choose the animals

Close the game and open `animals.json` next to the launchers in a text editor. Use clip filenames without the `.mp4` extension.

- `practice` is one warm-up animal. Its score is excluded from the final results.
- `rounds` lists the scored animals in play order. Include at least one, list each only once, and use a different animal for practice.
- `comparisons` is optional. It selects extra candidates for Animal Match. Practice and scored clips are included automatically. If you omit this field, every MP4 in the game folder is available for comparison.

For example, this plays Cow for practice, then Fox, Penguin, and Lemur. Flamingo appears only as a comparison candidate.
```json
{
  "practice": "Cow",
  "rounds": ["Fox", "Penguin", "Lemur"],
  "comparisons": ["Fox", "Penguin", "Lemur", "Flamingo"]
}
```

To add a new animal:

1. Copy an MP4 that has both video and the animal's original call into the same folder as `animals.json`. For example, copy in `Eagle.mp4`.
2. Add `"Eagle"` to `rounds` to play it, set it as `practice` for a warm-up, or add it to `comparisons` as a comparison-only animal. If you omitted `comparisons`, copying the MP4 in is enough to make it a comparison candidate.
3. Save `animals.json`, run `Check setup.cmd`, and relaunch the game. New or changed clips require fresh reference embeddings on the next launch.

Player Rivals uses scores from the same scored lineup and order. The included leaderboard uses the default lineup.

## Build from source on Windows

Run these commands from the source folder using a Windows x64 Python installation provided by Conda.

```powershell
conda env create -f environment.yaml
conda run -n animal-sounds python -m pip install "pyinstaller==6.22.3" "backports.tarfile==1.2.0"
conda run --no-capture-output -n animal-sounds python build_windows.py
```

The build is written to `release/Animal Sounds` and packaged as `release/Animal-Sounds-Windows-x64.zip`. Run `Check setup.cmd` from the extracted folder once to download YAMNet and verify the clips and inference runtime. Test a real round in each mode on a clean Windows PC.

Use the `release/github-source` staging folder for the source repository. The build script creates it from an explicit list of project files and approved clips.

## Publish on GitHub

1. Review the staged source, video credits, and licenses. Add the source-code license you want to grant. Before distributing bundled binaries, review the exact FFmpeg build, its notices and corresponding source obligations, plus the bundled Python dependencies.
2. Create an empty public GitHub repository. Copy only `release/github-source` into a fresh folder and run the commands below from there. Replace the URL with your repository URL.

```powershell
git init -b main
git add .
git diff --cached --name-only
git commit -m "Initial Windows source release"
git remote add origin https://github.com/YOUR-NAME/animal-sounds.git
git push -u origin main
```

3. Once the clean-machine tests and binary license review are complete, create a GitHub Release, tag it `v0.1.0`, and attach the ZIP produced by the build. Keep the executable, `_internal`, launchers, seed scores, and videos together in the ZIP.
