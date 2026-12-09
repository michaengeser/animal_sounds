"""Store team runs, microphone takes, and the local leaderboard."""

from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
import wave

import numpy as np

from animal_sounds import ROOT


RESULTS_ROOT = ROOT / "party-results"


def results_root(folder=None):
    root = (RESULTS_ROOT if folder is None else folder).resolve()
    if not root.is_relative_to(ROOT) or root == ROOT:
        raise ValueError("Party results must stay inside the workspace.")
    return root


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class TeamRun:
    def __init__(self, team, *, folder=None, metadata=None, save_audio=True):
        self.save_audio = save_audio
        run_id = uuid4().hex
        self.folder = results_root(folder) / run_id
        self.folder.mkdir(parents=True)
        self.data = {
            "id": run_id,
            "team": team,
            "started_at": timestamp(),
            "completed_at": None,
            "score": 0,
            "attempts": [],
        }
        if metadata:
            self.data.update(metadata)
        self.save()

    def save(self):
        save_result(self.folder, self.data)


    def save_take(self, animal, samples, rate, error=None, *, practice=False):
        takes = self.data["attempts"]
        filename = None
        if self.save_audio:
            filename = f"{len(takes) + 1:02d}-{animal.lower()}.wav"
            pcm = np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2")
            with wave.open(str(self.folder / filename), "wb") as audio:
                audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                audio.writeframes(pcm.tobytes())
        takes.append({"animal": animal, "recording": filename, "practice": practice,
                      "points": None, "error": error})
        self.save()

    def finish_take(self, scores, rank, points, complete=False, error=None):
        take = self.data["attempts"][-1]
        take.update({
            "similarities": {animal: score for animal, score, _ in scores},
            "rank": rank,
            "points": points,
            "error": error,
        })
        if points is not None:
            self.data["score"] += points
        if complete:
            self.data["completed_at"] = timestamp()
        self.save()


def save_result(folder, data):
    handle = NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, suffix=".tmp", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.replace(folder / "result.json")
    finally:
        temporary.unlink(missing_ok=True)


def completed_runs(folder=None):
    root = results_root(folder)
    for path in root.glob("*/result.json"):
        if not path.resolve().is_relative_to(root):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["completed_at"]:
                yield data
        except (OSError, ValueError, TypeError, KeyError) as error:
            print(f"Skipping unreadable leaderboard entry {path.parent.name}: {error}", flush=True)


def top_teams(limit=10, *, folder=None, include=None):
    entries = [(data["id"], data["team"], int(data["score"]), data["completed_at"])
               for data in completed_runs(folder) if include is None or include(data)]
    entries.sort(key=lambda row: (-row[2], row[3], row[0]))
    best_by_name = {}
    for row in entries:
        best_by_name.setdefault(row[1].casefold(), row)
    return list(best_by_name.values())[:limit]
