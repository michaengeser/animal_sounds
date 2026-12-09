"""Play Animal Sounds 2 as a reference player or contestant."""

import argparse
import math
from time import perf_counter

import numpy as np
import pygame
from scipy.io import wavfile
from scipy.signal import resample_poly

from animal_sounds import MODEL_RATE, ROOT, aligned_similarity, load_model, prepare_audio, reference_embeddings, window_embeddings
from party_game import ACCENT, BACKGROUND, FOREGROUND, MUTED, ROUND_ORDER, PartyGame, main
from party_results import TeamRun, completed_runs, save_result


RESULTS = ROOT / "party-results-2"
PAGE_SIZE = 11
OVERALL_LIMIT = 10
BOARD_ROW_Y = 205
BOARD_ROW_HEIGHT = 28
REVEAL_STEP_SECONDS = 0.65
SHIFT_SECONDS = 0.1
SHIFT_SAMPLES = round(SHIFT_SECONDS * MODEL_RATE)
SHIFT_STEP_SAMPLES = round(0.01 * MODEL_RATE)
RECORDING_TAIL_SECONDS = 0.5


def best_similarity(model, reference, samples, length):
    return best_similarities(model, {"target": reference}, samples, length)[0][1:]


def best_similarities(model, references, samples, length):
    prepared = prepare_audio(samples, length)
    best = {}
    # Try zero first and prefer smaller shifts when scores tie.
    advances = sorted(range(-SHIFT_SAMPLES, SHIFT_SAMPLES + 1, SHIFT_STEP_SAMPLES), key=abs)
    for advance in advances:
        frames = window_embeddings(model, prepared, advance=advance)
        for animal, reference in references.items():
            value, _ = aligned_similarity(reference, frames, shifts=(0,))
            if animal not in best or value > best[animal][0]:
                best[animal] = value, advance / MODEL_RATE
    return sorted(((animal, *result) for animal, result in best.items()), key=lambda row: -row[1])


def recalculate():
    runs = list(completed_runs(RESULTS))
    if not runs:
        print("No completed Animal Sounds 2 runs to recalculate.")
        return
    model = load_model()
    references, durations, _ = reference_embeddings(model)
    by_id = {run["id"]: run for run in runs}
    for run in runs:
        folder = (RESULTS / run["id"]).resolve()
        if folder.parent != RESULTS.resolve():
            raise ValueError(f"Result folder is outside the results directory: {run['id']}")
        for take in run["attempts"]:
            animal = take["animal"]
            if take.get("error") or animal not in take.get("similarities", {}):
                continue
            path = (folder / take["recording"]).resolve()
            if path.parent != folder:
                raise ValueError(f"Recording is outside its run directory: {path.name}")
            rate, audio = wavfile.read(path)
            divisor = math.gcd(rate, MODEL_RATE)
            audio = resample_poly(audio.astype(np.float32) / 32767, MODEL_RATE // divisor, rate // divisor)
            length = min(len(audio), round((durations[animal] + RECORDING_TAIL_SECONDS) * MODEL_RATE))
            score, shift = best_similarity(model, references[animal], audio, length)
            take["similarities"][animal] = score
            take["advance_seconds"] = shift
            run["animal_scores"][animal] = score
        run["similarity_average"] = math.fsum(run["animal_scores"][animal] for animal in ROUND_ORDER) / len(ROUND_ORDER)
        run.pop("similarity_total", None)
    for run in runs:
        benchmark = [by_id[run_id] for run_id in run["reference_ids"] if run_id in by_id]
        run["score"] = sum(run["similarity_average"] > ref["similarity_average"] for ref in benchmark)
        for take in run["attempts"]:
            animal = take["animal"]
            if animal in take.get("similarities", {}) and not take.get("error"):
                take["rank"] = 1 + sum(
                    ref["animal_scores"].get(animal, -math.inf) > take["similarities"][animal]
                    for ref in benchmark
                )
        save_result(RESULTS / run["id"], run)
    highest = max(run["animal_scores"][animal] for run in runs for animal in ROUND_ORDER)
    print(f"Recalculated {len(runs)} completed runs. Highest scored-round cosine similarity: {highest:.4f}")


class AnimalSounds2(PartyGame):
    title = "Animal Sounds 2"
    name_prompt = "Enter your player name"
    recording_tail = RECORDING_TAIL_SECONDS
    video_rect = (32, 63, 896, 504)
    video_label_y = 584

    def __init__(self, screen, model, references, durations, *, role, **lineup):
        self.role = role
        super().__init__(screen, model, references, durations, **lineup)

    def create_run(self, team):
        self.benchmark = [run for run in completed_runs(RESULTS) if run["role"] == "reference"]
        return TeamRun(team, folder=RESULTS, metadata={
            "role": self.role, "animal_scores": {}, "similarity_average": None,
            "reference_ids": [run["id"] for run in self.benchmark],
        })

    def score_round(self):
        similarity, shift = best_similarity(self.model, self.references[self.animal], self.attempt, len(self.attempt))
        data = self.team_run.data
        data["animal_scores"][self.animal] = similarity
        rows = [run for run in self.benchmark if self.animal in run["animal_scores"]] + [data]
        self.board = self.ranked(rows, lambda run: run["animal_scores"][self.animal])
        self.page = next(i for i, row in enumerate(self.board) if row[0]["id"] == data["id"]) // PAGE_SIZE
        rank = 1 + sum(value > similarity for _, value in self.board)

        complete = self.round_index == len(ROUND_ORDER)
        if complete:
            average = math.fsum(data["animal_scores"][animal] for animal in ROUND_ORDER) / len(ROUND_ORDER)
            data["similarity_average"] = average
            data["score"] = sum(average > run["similarity_average"] for run in self.benchmark)
        data["attempts"][-1]["advance_seconds"] = shift
        self.team_run.finish_take([(self.animal, similarity, shift)], rank, None, complete=complete)

    def replay_audio(self, state, samples):
        if state == "imitation":
            samples = samples[SHIFT_SAMPLES:]
        peak = np.max(np.abs(samples), initial=0)
        if peak == 0:
            return samples
        active = samples[np.abs(samples) >= peak * 0.08]
        rms = np.sqrt(np.mean(active ** 2))
        target = 0.13 if state == "imitation" else 0.10
        return samples * min(target / rms, 0.85 / peak)

    def replay_duration(self, state):
        return self.duration + (self.recording_tail - SHIFT_SECONDS if state == "imitation" else 0)

    @staticmethod
    def ranked(runs, value):
        return sorted(((run, value(run)) for run in runs),
                      key=lambda row: (-row[1], row[0]["started_at"], row[0]["id"]))

    def show_final(self):
        data = self.team_run.data
        self.board = self.ranked([*self.benchmark, data], lambda run: run["similarity_average"])
        self.current_index = next(i for i, (run, _) in enumerate(self.board) if run["id"] == data["id"])
        self.page = (len(self.board) - 1) // PAGE_SIZE
        self.revealed_points = 0
        self.started = perf_counter()
        self.state = "reveal"

    def on_space(self):
        if self.state == "reveal_done":
            contestants = (run for run in completed_runs(RESULTS) if run["role"] == "contestant")
            self.board = self.ranked(contestants, lambda run: run["similarity_average"])[:OVERALL_LIMIT]
            self.page = 0
            self.state = "final"
        else:
            super().on_space()

    def update(self, now):
        if self.state == "reveal":
            step = int((now - self.started) / REVEAL_STEP_SECONDS)
            points = self.team_run.data["score"]
            if step > points:
                self.page = self.current_index // PAGE_SIZE
                self.state = "reveal_done"
            elif step > self.revealed_points:
                self.revealed_points = step
                self.page = (len(self.board) - step) // PAGE_SIZE
        else:
            super().update(now)

    def on_key(self, key):
        if self.state in ("result", "reveal_done", "final") and key in (pygame.K_LEFT, pygame.K_RIGHT):
            last_page = (len(self.board) - 1) // PAGE_SIZE
            self.page = max(0, min(last_page, self.page + (1 if key == pygame.K_RIGHT else -1)))

    def draw(self, now):
        if self.state not in ("result", "reveal", "reveal_done", "final"):
            super().draw(now)
            if self.state == "team":
                self.text("Reference player" if self.role == "reference" else "Contestant", 27, 194, MUTED)
            return

        self.screen.fill(BACKGROUND)
        if self.state in ("reveal", "reveal_done"):
            self.draw_reveal(now)
            return

        data = self.team_run.data
        if self.state == "result":
            similarity = data["animal_scores"][self.animal]
            self.text(f"{self.animal} · {similarity:.4f}", 48, 83, ACCENT)
            subtitle = "Practice · Excluded from the total" if self.is_practice else f"Round {self.round_index} of {len(ROUND_ORDER)}"
            self.text(subtitle, 27, 125, MUTED)
            self.draw_board("Cosine similarity")
            next_screen = "points reveal" if self.round_index == len(ROUND_ORDER) else "next round"
            self.text(f"Space for the {next_screen}", 27, 560, ACCENT)
        else:
            self.text("Overall leaderboard", 48, 77)
            points = data["score"]
            self.text(f"{self.team_name} · {data['similarity_average']:.4f} average · {points} points", 27, 125, ACCENT)
            self.draw_board("Average similarity")
            self.text("Space for a new player · Esc to exit", 27, 560, ACCENT)

    def draw_reveal(self, now):
        done = self.state == "reveal_done"
        shown = self.team_run.data["score"] if done else self.revealed_points
        first_visible = 0 if done else len(self.board) - shown
        self.text("Ranking against references", 48, 77)
        self.text(f"{shown} / {len(self.benchmark)} points", 34, 125, ACCENT)
        self.draw_board("Average similarity", first_visible=first_visible, show_pages=done)
        if done:
            self.text("Space for the overall leaderboard", 27, 560, ACCENT)
        elif shown:
            age = max(0.0, now - self.started - shown * REVEAL_STEP_SECONDS)
            progress = min(1.0, age / REVEAL_STEP_SECONDS)
            y = BOARD_ROW_Y + (first_visible % PAGE_SIZE) * BOARD_ROW_HEIGHT - round(18 * progress)
            color = tuple(round(a + (b - a) * progress) for a, b in zip(ACCENT, BACKGROUND))
            self.text("+1", 34, y, color, 896)

    def draw_board(self, score_label, *, first_visible=0, show_pages=True):
        self.text("Player", 27, 172, MUTED, 172, "midleft")
        self.text("Mode", 27, 172, MUTED, 610, "midleft")
        self.text(score_label, 27, 172, MUTED, 830, "midright")
        start = self.page * PAGE_SIZE
        for index, (run, score) in enumerate(self.board[start:start + PAGE_SIZE], start=start):
            y = BOARD_ROW_Y + (index - start) * BOARD_ROW_HEIGHT
            if index < first_visible:
                self.text("—", 27, y, MUTED, 830, "midright")
                continue
            color = ACCENT if run["id"] == self.team_run.data["id"] else FOREGROUND
            self.text(f"{index + 1}.", 27, y, color, 150, "midright")
            self.text(run["team"], 27, y, color, 172, "midleft")
            self.text(run["role"].capitalize(), 27, y, color, 610, "midleft")
            self.text(f"{score:.4f}", 27, y, color, 830, "midright")
        if show_pages and len(self.board) > PAGE_SIZE:
            pages = (len(self.board) - 1) // PAGE_SIZE + 1
            self.text(f"←  Page {self.page + 1} of {pages}  →", 27, 525, MUTED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--mode", choices=("reference", "contestant"))
    action.add_argument("--recalculate", action="store_true", help="Rescore completed runs from their saved WAVs")
    args = parser.parse_args()
    if args.recalculate:
        recalculate()
    else:
        main(AnimalSounds2, role=args.mode)
