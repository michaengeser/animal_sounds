"""Windows release launcher for the two local Animal Sounds games."""

import argparse
import json
import math
import sys

from animal_sounds import PRACTICE_ANIMAL, ROOT, load_model, reference_embeddings, workspace_file
from animal_sounds_2 import AnimalSounds2, best_similarities, best_similarity
from party_game import ACCENT, BACKGROUND, FOREGROUND, MUTED, ROUND_ORDER, PartyGame, main
from party_results import TeamRun, completed_runs, top_teams


ANIMAL_RESULTS = ROOT / "player-data" / "animals"
RIVAL_RESULTS = ROOT / "player-data" / "rivals"


class AnimalMatch(AnimalSounds2):
    title = "Animal Sounds · Animal Match"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, role="animal-match", **kwargs)

    def create_run(self, team):
        return TeamRun(team, folder=ANIMAL_RESULTS, save_audio=False)

    def score_round(self):
        references = {animal: frames for animal, frames in self.references.items()
                      if animal != PRACTICE_ANIMAL or self.is_practice}
        self.results = best_similarities(self.model, references, self.attempt, len(self.attempt))
        target = next(value for animal, value, _ in self.results if animal == self.animal)
        self.rank = 1 + sum(value > target for _, value, _ in self.results)
        self.points = None if self.is_practice else max(0, 3 - self.rank)
        self.total += self.points or 0
        self.team_run.finish_take(self.results, self.rank, self.points,
                                  complete=self.round_index == len(ROUND_ORDER))

    def show_final(self):
        self.leaderboard = top_teams(folder=ANIMAL_RESULTS)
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
        return [*self.seed, *completed_runs(RIVAL_RESULTS)]

    def create_run(self, team):
        return TeamRun(team, folder=RIVAL_RESULTS, save_audio=False,
                       metadata={"animal_scores": {}, "similarity_average": None})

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
        complete = self.round_index == len(ROUND_ORDER)
        if complete:
            data["similarity_average"] = math.fsum(data["animal_scores"][animal] for animal in ROUND_ORDER) / len(ROUND_ORDER)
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
            prompt = "Space for your average ranking" if self.round_index == len(ROUND_ORDER) else "Space for the next round"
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("animals", "rivals", "check"))
    args = parser.parse_args()
    if args.mode == "check":
        workspace_file("seed-scores.json")
        model = load_model()
        references, durations, _ = reference_embeddings(model)
        print(f"Ready: {len(references)} clips and YAMNet loaded.")
    else:
        main(AnimalMatch if args.mode == "animals" else PlayerRivals)
