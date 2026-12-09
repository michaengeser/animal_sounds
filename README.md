# Animal Sounds for Windows

Imitate animal calls and score how they sound. By default, both games start with Cow practice and then play Fox, Flamingo, Giraffe, Koala, and Lemur. Use Space to advance and Esc to exit.

- **Animal Match** compares each imitation with the animal clips. The correct animal earns two points when ranked first and one when ranked second.
- **Player Rivals** compares your score for the correct animal with previous players. Each round and the final average show your position with up to five players above and five below. The last screen shows the overall top ten.

## Run the portable download

1. Extract the entire ZIP to a writable folder.
2. Double-click `Play Animal Match.cmd` or `Play Player Rivals.cmd`. The portable build includes Python and its dependencies. The first launch needs internet access to download the public YAMNet model.
3. Allow microphone access if Windows prompts. If capture is blocked, check **Settings → Privacy & security → Microphone → Let desktop apps access your microphone**. Check your default output device if you cannot hear replays.

The published seed leaderboard contains team names and scores. Later scores are stored under `player-data` in the extracted folder. Keep using that folder for a shared event leaderboard. Separate installations each have their own results. The portable game replays microphone audio in memory and saves scores only.

## Run from the GitHub source on Windows

Open a Miniconda Prompt in the checkout and install the environment once. You can then double-click the same launchers in the checkout or start either mode from the prompt.

```powershell
conda env create -f environment.yaml
conda run --no-capture-output -n animal-sounds python public_game.py animals
conda run --no-capture-output -n animal-sounds python public_game.py rivals
```

`Check setup.cmd` checks the model, reference audio, and all selected round videos. For a quick file and lineup check without loading YAMNet, run `conda run -n animal-sounds python public_game.py validate`.

## Choose the animals

Edit `animals.json` next to the launchers. Use each clip's filename without the `.mp4` extension. The order in `rounds` is the order in which the scored rounds play.

```json
{
  "practice": "Cow",
  "rounds": ["Fox", "Penguin", "Lemur"],
  "comparisons": ["Fox", "Penguin", "Lemur", "Flamingo"]
}
```

To add an animal, copy its MP4 with sound into the game folder, add its name to `rounds` or `comparisons`, and restart. Omit `comparisons` to use every MP4 in the folder as a candidate. The selected rounds are included automatically. Player Rivals ranks scores from the same scored lineup, so a custom lineup starts with its own rankings.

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
