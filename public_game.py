"""Windows release launcher for the two local Animal Sounds games."""

import argparse
import json
import math

from animal_sounds import PRACTICE_ANIMAL, REFERENCE_ANIMALS, ROOT, load_model, reference_embeddings, workspace_file
from animal_sounds_2 import AnimalSounds2, best_similarities, best_similarity
from party_game import ACCENT, BACKGROUND, FOREGROUND, MUTED, ROUND_ORDER, PartyGame, load_video, main
from party_results import TeamRun, completed_runs, top_teams


ANIMAL_RESULTS = ROOT / "player-data" / "animals"
RIVAL_RESULTS = ROOT / "player-data" / "rivals"


def available_clips():
    clips = {}
    for path in sorted(ROOT.iterdir(), key=lambda candidate: candidate.name.casefold()):
        if path.suffix.casefold() == ".mp4" and path.resolve().is_relative_to(ROOT) and path.is_file():
            if path.stem.casefold() in clips:
                raise ValueError(f"Two MP4s share the same animal name: {path.stem}.")
            clips[path.stem.casefold()] = path
    return clips


def load_lineup():
    """Resolve the host's ordered rounds and comparison pool against local MP4s."""
    config_path = ROOT / "animals.json"
    config = (json.loads(workspace_file("animals.json").read_text(encoding="utf-8-sig"))
              if config_path.exists() else {"practice": PRACTICE_ANIMAL, "rounds": list(ROUND_ORDER)})
    if not isinstance(config, dict):
        raise ValueError("animals.json must contain a JSON object.")
    clips = available_clips()

    def find_clip(name):
        if not isinstance(name, str) or name.strip().casefold() not in clips:
            raise ValueError(f"No matching MP4 for {name!r} in the game folder.")
        return clips[name.strip().casefold()].stem

    def find_list(names, field):
        if not isinstance(names, list) or not names:
            raise ValueError(f"animals.json must have a nonempty '{field}' list.")
        selected = tuple(find_clip(name) for name in names)
        if len(set(selected)) != len(selected):
            raise ValueError(f"Each animal in '{field}' may appear only once.")
        return selected

    practice = find_clip(config.get("practice"))
    rounds = find_list(config.get("rounds"), "rounds")
    if practice in rounds:
        raise ValueError("Choose a practice animal outside the scored rounds.")
    candidates = find_list(config["comparisons"], "comparisons") if "comparisons" in config else tuple(path.stem for path in clips.values())
    sources = {name: clips[name.casefold()] for name in dict.fromkeys((*candidates, practice, *rounds))}
    return practice, rounds, sources


def saved_lineup(run):
    # Scores saved before lineups were configurable all used the original five rounds.
    return tuple(run.get("lineup", ROUND_ORDER))


class AnimalMatch(AnimalSounds2):
    title = "Animal Sounds · Animal Match"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, role="animal-match", **kwargs)

    def create_run(self, team):
        return TeamRun(team, folder=ANIMAL_RESULTS, save_audio=False, metadata={
            "lineup": self.round_order, "comparisons": sorted(set(self.references) - {self.practice_animal}),
        })

    def score_round(self):
        references = {animal: frames for animal, frames in self.references.items()
                      if animal != self.practice_animal or self.is_practice}
        self.results = best_similarities(self.model, references, self.attempt, len(self.attempt))
        target = next(value for animal, value, _ in self.results if animal == self.animal)
        self.rank = 1 + sum(value > target for _, value, _ in self.results)
        self.points = None if self.is_practice else max(0, 3 - self.rank)
        self.total += self.points or 0
        self.team_run.finish_take(self.results, self.rank, self.points,
                                  complete=self.round_index == len(self.round_order))

    def show_final(self):
        candidates = set(self.references) - {self.practice_animal}
        self.leaderboard = top_teams(folder=ANIMAL_RESULTS, include=lambda run:
                                     saved_lineup(run) == self.round_order and
                                     set(run.get("comparisons", set(REFERENCE_ANIMALS) - {PRACTICE_ANIMAL})) == candidates)
        self.state = "final"

    update = PartyGame.update
    on_space = PartyGame.on_space
    on_key = PartyGame.on_key
    draw = PartyGame.draw


class PlayerRivals(AnimalSounds2):
    title = "Animal Sounds · Player Rivals"

    def __init__(self, *args, **kwargs):
        self.seed = json.loads(workspace_file("seed-scores.json").read_text(encoding="utf-8"))
        super().__init__(*args, role="rivals", **kwargs)

    def players(self):
        return [run for run in [*self.seed, *completed_runs(RIVAL_RESULTS)]
                if saved_lineup(run) == self.round_order]

    def create_run(self, team):
        return TeamRun(team, folder=RIVAL_RESULTS, save_audio=False,
                       metadata={"animal_scores": {}, "similarity_average": None, "lineup": self.round_order})

    def nearby(self, players, value):
        ranked = self.ranked(players, value)
        current_id = self.team_run.data["id"]
        index = next(i for i, (run, _) in enumerate(ranked) if run["id"] == current_id)
        start = max(0, index - 5)
        return list(enumerate(ranked[start:index + 6], start=start + 1))

    def score_round(self):
        similarity, shift = best_similarity(self.model, self.references[self.animal], self.attempt, len(self.attempt))
        data = self.team_run.data
        data["animal_scores"][self.animal] = similarity
        peers = [run for run in self.players() if self.animal in run["animal_scores"]]
        self.neighbors = self.nearby([*peers, data], lambda run: run["animal_scores"][self.animal])
        rank = 1 + sum(run["animal_scores"][self.animal] > similarity for run in peers)
        complete = self.round_index == len(self.round_order)
        if complete:
            data["similarity_average"] = math.fsum(data["animal_scores"][animal] for animal in self.round_order) / len(self.round_order)
        data["attempts"][-1]["advance_seconds"] = shift
        self.team_run.finish_take([(self.animal, similarity, shift)], rank, None, complete=complete)

    def show_final(self):
        self.neighbors = self.nearby(self.players(), lambda run: run["similarity_average"])
        self.state = "nearby"

    def on_space(self):
        if self.state == "nearby":
            top = self.ranked(self.players(), lambda run: run["similarity_average"])[:10]
            self.neighbors = list(enumerate(top, start=1))
            self.state = "final"
        else:
            PartyGame.on_space(self)

    update = PartyGame.update
    on_key = PartyGame.on_key

    def draw(self, now):
        if self.state not in ("result", "nearby", "final"):
            PartyGame.draw(self, now)
            return
        self.screen.fill(BACKGROUND)
        if self.state == "result":
            value = self.team_run.data["animal_scores"][self.animal]
            self.text(f"{self.animal} · {value:.4f}", 48, 71, ACCENT)
            subtitle = "Practice · Excluded from the average" if self.is_practice else "Players near your score"
            prompt = "Space for your average ranking" if self.round_index == len(self.round_order) else "Space for the next round"
            score_label = "Cosine similarity"
        else:
            self.text("Average ranking" if self.state == "nearby" else "Overall top 10", 48, 71)
            subtitle = f"{self.team_name} · {self.team_run.data['similarity_average']:.4f} average"
            prompt = "Space for the overall top 10" if self.state == "nearby" else "Space for a new player · Esc to exit"
            score_label = "Average similarity"
        self.text(subtitle, 27, 119, ACCENT)
        self.text("Player", 27, 166, MUTED, 172, "midleft")
        self.text(score_label, 27, 166, MUTED, 810, "midright")
        for row, (position, (player, score)) in enumerate(self.neighbors):
            y = 201 + 28 * row
            color = ACCENT if player["id"] == self.team_run.data["id"] else FOREGROUND
            self.text(f"{position}.", 27, y, color, 147, "midright")
            self.text(player["team"], 27, y, color, 172, "midleft")
            self.text(f"{score:.4f}", 27, y, color, 810, "midright")
        self.text(prompt, 27, 560, ACCENT)


def launch():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("animals", "rivals", "check", "validate"))
    args = parser.parse_args()
    try:
        practice, rounds, sources = load_lineup()
    except (OSError, ValueError) as error:
        parser.exit(1, f"Animal lineup: {error}\n")
    print(f"Practice: {practice}. Rounds: {', '.join(rounds)}. Comparison clips: {len(sources)}.", flush=True)
    try:
        if args.mode in ("rivals", "check", "validate"):
            seed = json.loads(workspace_file("seed-scores.json").read_text(encoding="utf-8"))
            if not isinstance(seed, list) or any(
                not isinstance(row, dict) or not {"id", "team", "started_at", "animal_scores", "similarity_average"} <= row.keys()
                for row in seed
            ):
                raise ValueError("seed-scores.json must contain a list of player scores.")
        if args.mode == "validate":
            print("Lineup, clip paths and seed scores checked. No model download needed.")
        elif args.mode == "check":
            print("Checking YAMNet and reference audio…", flush=True)
            model = load_model()
            references, _, _ = reference_embeddings(model, sources)
            # Full decoding is useful for setup diagnostics, and stays off the normal launch path.
            for animal in (practice, *rounds):
                print(f"Checking video: {sources[animal].name}", flush=True)
                load_video(animal, path=sources[animal])
            print(f"Ready: {len(references)} reference clips and all round videos checked.")
        else:
            main(AnimalMatch if args.mode == "animals" else PlayerRivals, sources=sources,
                 practice_animal=practice, round_order=rounds, clip_paths=sources)
    except Exception as error:
        parser.exit(1, f"Animal Sounds could not continue: {error}\n")


if __name__ == "__main__":
    launch()
