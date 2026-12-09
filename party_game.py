"""Play a practice round and five scored rounds of Animal Sounds."""

import math
import subprocess
from time import perf_counter

import numpy as np
import pygame
import sounddevice as sd
from imageio_ffmpeg import get_ffmpeg_exe
from scipy.signal import resample_poly

from animal_sounds import (
    MODEL_RATE, PRACTICE_ANIMAL, decode_audio, load_model, reference_embeddings, score_attempt, workspace_file,
)
from party_results import TeamRun, top_teams


ROUND_ORDER = ("Fox", "Flamingo", "Giraffe", "Koala", "Lemur")
VIDEO_SIZE = (640, 360)
SCREEN_SIZE = (960, 600)
VIDEO_FPS = 24
FRAME_BYTES = math.prod(VIDEO_SIZE) * 3
REPLAY_TITLE_SECONDS = 1.0
RECORDING_DRAIN_SECONDS = 0.5
TEAM_NAME_LIMIT = 26
BACKGROUND = (21, 28, 29)
FOREGROUND = (250, 246, 232)
ACCENT = (196, 231, 153)
MUTED = (167, 182, 175)


def load_video(animal, *, path=None):
    """Decode just the picture, with a fixed frame rate for timed playback."""
    width, height = VIDEO_SIZE
    filters = (f"fps={VIDEO_FPS}:start_time=0,scale={width}:{height}:"
               f"force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2")
    result = subprocess.run(
        [get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(path or workspace_file(animal + ".mp4")),
         "-map", "0:v:0", "-an", "-vf", filters, "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
        capture_output=True,
    )
    if result.returncode or not result.stdout or len(result.stdout) % FRAME_BYTES:
        detail = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"Could not load {animal}.mp4. {detail}")
    return result.stdout


def final_comment(points):
    if points >= 9:
        return "The zoo would like a word about your résumé."
    if points >= 6:
        return "Field notes indicate an unusually convincing human."
    if points >= 3:
        return "The animals would like a second opinion."
    return "A fascinating result for the control group."


class PartyGame:
    title = "Animal Sounds"
    name_prompt = "Enter your team name"
    recording_tail = 0.0
    video_rect = (80, 79, 800, 450)
    video_label_y = 560

    def __init__(self, screen, model, references, durations, *, practice_animal=PRACTICE_ANIMAL,
                 round_order=ROUND_ORDER, clip_paths=None):
        self.screen = screen
        self.model = model
        self.references = references
        self.durations = durations
        self.practice_animal = practice_animal
        self.round_order = tuple(round_order)
        self.clip_paths = clip_paths
        self.fonts = {size: pygame.font.Font(None, size) for size in (27, 34, 48, 96, 142)}
        self.started = 0.0
        self.input_stream = None
        self.team_entry()
        self.preload_media(self.practice_animal)

    def preload_media(self, animal):
        path = self.clip_paths[animal] if self.clip_paths is not None else workspace_file(animal + ".mp4")
        video = load_video(animal, path=path)
        original, _ = decode_audio(path)
        self.next_media = video, original

    def team_entry(self):
        self.round_index = 0
        self.total = 0
        self.team_name = ""
        self.team_run = None
        self.state = "team"
        self.video = b""
        self.recording = None
        self.attempt = None
        pygame.key.start_text_input()

    def add_team_text(self, text):
        printable = "".join(character for character in text if character.isprintable())
        self.team_name = (self.team_name + printable).lstrip()[:TEAM_NAME_LIMIT]

    def start_team(self):
        team = self.team_name.strip()
        if team:
            self.team_name = team
            self.team_run = self.create_run(team)
            pygame.key.stop_text_input()
            self.state = "title"

    def create_run(self, team):
        return TeamRun(team)

    def show_final(self):
        self.leaderboard = top_teams()
        self.state = "final"

    def score_round(self):
        self.results, self.rank, points = score_attempt(
            self.model, self.references, self.animal, self.attempt, self.sample_count
        )
        self.points = None if self.is_practice else points
        self.total += self.points or 0
        self.team_run.finish_take(self.results, self.rank, self.points,
                                  complete=self.round_index == len(self.round_order))

    @property
    def animal(self):
        return self.practice_animal if self.is_practice else self.round_order[self.round_index - 1]

    @property
    def is_practice(self):
        return self.round_index == 0

    @property
    def duration(self):
        return self.durations[self.animal]

    @property
    def sample_count(self):
        return round(self.duration * MODEL_RATE)

    def on_space(self):
        if self.state == "final":
            self.team_entry()
        elif self.state == "title":
            self.video, self.original = self.next_media
            self.next_media = None
            self.state = "preview"
            self.started = perf_counter()
        elif self.state in ("ready", "retry"):
            if self.input_stream is None:
                self.prepare_recording()
            if self.input_stream is not None:
                self.started = perf_counter()
                self.state = "countdown"
        elif self.state == "result":
            self.video = b""
            if self.round_index == len(self.round_order):
                self.show_final()
            else:
                self.round_index += 1
                self.state = "title"

    def prepare_recording(self):
        try:
            self.rate = round(sd.query_devices(kind="input")["default_samplerate"])
            self.recording = np.zeros(round((self.duration + self.recording_tail) * self.rate), dtype=np.float32)
            self.capture_start = None
            self.captured_until = 0
            self.capture_error = None
            self.input_stream = sd.InputStream(samplerate=self.rate, channels=1, dtype="float32",
                                              latency="low", callback=self.capture_audio)
            self.input_stream.start()
        except (sd.PortAudioError, ValueError) as error:
            self.retry(f"Microphone unavailable. {error}")
            return

    def capture_audio(self, data, frames, time_info, status):
        start = self.capture_start
        if start is None:
            return  # Discard microphone input until the recording video starts.
        if time_info.inputBufferAdcTime:
            offset = round((time_info.inputBufferAdcTime - start) * self.rate)
        else:
            # Some Windows drivers omit ADC timestamps. Keep their buffers in arrival order.
            offset = self.captured_until
        first = max(0, offset)
        end = min(len(self.recording), offset + frames)
        if first < end:
            self.recording[first:end] = data[first - offset:end - offset, 0]
            if status:
                self.capture_error = status
            self.captured_until = max(self.captured_until, end)

    def close_input(self):
        if self.input_stream is not None:
            self.input_stream.close()
            self.input_stream = None

    def update(self, now):
        elapsed = now - self.started
        if self.state == "preview" and elapsed >= self.duration:
            self.state = "ready"
            self.prepare_recording()
        elif self.state == "countdown" and elapsed >= 3:
            self.capture_start = self.input_stream.time
            self.started = now
            self.state = "recording"
        elif self.state == "recording" and elapsed >= self.duration + self.recording_tail:
            if (self.captured_until < len(self.recording)
                    and elapsed < self.duration + self.recording_tail + RECORDING_DRAIN_SECONDS):
                return
            self.close_input()
            if self.capture_error or self.captured_until < len(self.recording):
                error = f"Recording interrupted ({self.capture_error or 'input timed out'})."
                if self.captured_until:
                    self.team_run.save_take(self.animal, self.recording[:self.captured_until], self.rate,
                                            error=error, practice=self.is_practice)
                self.retry(error)
                return
            self.team_run.save_take(self.animal, self.recording, self.rate, practice=self.is_practice)
            divisor = math.gcd(self.rate, MODEL_RATE)
            self.attempt = resample_poly(self.recording, MODEL_RATE // divisor, self.rate // divisor)
            self.recording = None
            self.state = "original_title"
            self.started = perf_counter()
        elif self.state in ("original_title", "imitation_title") and elapsed >= REPLAY_TITLE_SECONDS:
            if self.state == "original_title":
                self.start_replay("original", self.original)
            else:
                self.start_replay("imitation", self.attempt)
        elif self.state in ("original", "imitation") and elapsed >= self.replay_duration(self.state):
            try:
                if self.audio_playing:
                    status = sd.wait()
                    if status:
                        print(f"{self.state.capitalize()} playback was interrupted ({status}).", flush=True)
            except sd.PortAudioError as error:
                print(f"Playback failed: {error}", flush=True)
            finally:
                sd.stop()
            if self.state == "original":
                self.state = "imitation_title"
                self.started = perf_counter()
            else:
                self.state = "scoring"
        elif self.state == "scoring":
            try:
                self.score_round()
                self.result_page = 0
            except ValueError as error:
                self.team_run.finish_take([], None, None, error=str(error))
                self.retry(str(error))
                self.prepare_recording()
            else:
                self.video = b""
                next_animal = self.practice_animal if self.round_index == len(self.round_order) else self.round_order[self.round_index]
                self.preload_media(next_animal)
                self.state = "result"
            finally:
                self.attempt = None

    def start_replay(self, state, samples):
        """Start the soundtrack and reset the video clock for this replay."""
        self.audio_playing = False
        try:
            rate = round(sd.query_devices(kind="output")["default_samplerate"])
            length = round(self.replay_duration(state) * MODEL_RATE)
            samples = self.replay_audio(state, samples)[:length]
            samples = np.pad(samples, (0, length - len(samples)))
            divisor = math.gcd(rate, MODEL_RATE)
            output = resample_poly(samples, rate // divisor, MODEL_RATE // divisor)
            sd.play(np.clip(output, -1, 1), samplerate=rate, blocking=False)
            self.audio_playing = True
        except (sd.PortAudioError, ValueError) as error:
            print(f"Could not play {state} audio: {error}", flush=True)
            sd.stop()
        self.started = perf_counter()
        self.state = state

    def replay_audio(self, state, samples):
        return samples

    def replay_duration(self, state):
        return self.duration

    def retry(self, message):
        self.close_input()
        sd.stop()
        self.recording = None
        print(f"Retry {self.animal}: {message}", flush=True)
        self.state = "retry"

    def text(self, value, size, y, color=FOREGROUND, x=SCREEN_SIZE[0] // 2, align="center"):
        surface = self.fonts[size].render(value, True, color)
        rect = surface.get_rect()
        setattr(rect, align, (x, y))
        self.screen.blit(surface, rect)

    def draw(self, now):
        self.screen.fill(BACKGROUND)
        if self.state == "team":
            self.text(self.title, 96, 142)
            self.text(self.name_prompt, 34, 244)
            field = pygame.Rect(160, 283, 640, 66)
            pygame.draw.rect(self.screen, ACCENT, field, width=2, border_radius=8)
            self.text(self.team_name + ("|" if int(now * 2) % 2 == 0 else ""), 34, field.centery)
            self.text("Press Enter to start", 34, 420, ACCENT if self.team_name.strip() else MUTED)
            self.text("Esc to exit", 27, 544, MUTED)
            return
        if self.state == "final":
            maximum = 2 * len(self.round_order)
            self.text(f"{self.team_name} · {self.total} / {maximum}", 48, 65, ACCENT)
            self.text(final_comment(self.total), 34, 112)
            self.text("Top 10 teams", 34, 171)
            for index, (_, name, score, _) in enumerate(self.leaderboard, start=1):
                y = 206 + 29 * index
                color = ACCENT if name.casefold() == self.team_name.casefold() else FOREGROUND
                self.text(f"{index:>2}.", 27, y, color, 227, "midright")
                self.text(name, 27, y, color, 254, "midleft")
                self.text(f"{score} / {maximum}", 27, y, color, 720, "midright")
            self.text("Space for a new team  ·  Esc to exit", 27, 555, MUTED)
            return

        heading = "Practice round" if self.is_practice else f"Round {self.round_index} of {len(self.round_order)}"
        self.text(heading, 27, 55, MUTED)
        if self.state == "title":
            self.text(self.animal, 142, 270)
            self.text("Press Space to watch", 34, 430, ACCENT)
        elif self.state in ("preview", "recording", "original", "imitation"):
            elapsed = max(0, now - self.started)
            index = min(int(elapsed * VIDEO_FPS), len(self.video) // FRAME_BYTES - 1)
            start = index * FRAME_BYTES
            frame = pygame.image.frombuffer(memoryview(self.video)[start:start + FRAME_BYTES], VIDEO_SIZE, "RGB")
            rect = pygame.Rect(self.video_rect)
            self.screen.blit(pygame.transform.smoothscale(frame, rect.size), rect.topleft)
            label = {
                "preview": "Watch the animal",
                "recording": "Recording • imitate the animal",
                "original": "Replay • original animal sound",
                "imitation": "Replay • your imitation",
            }[self.state]
            if self.state in ("original", "imitation") and not self.audio_playing:
                label += " (audio unavailable)"
            self.text(label, 27, self.video_label_y, MUTED if self.state == "preview" else ACCENT)
        elif self.state == "ready":
            self.text("Your turn", 96, 249)
            self.text("Press Space to start the countdown", 34, 360, ACCENT)
        elif self.state == "countdown":
            self.text(str(max(1, 3 - int(now - self.started))), 142, 280, ACCENT)
        elif self.state in ("original_title", "imitation_title"):
            label = "Original sound" if self.state == "original_title" else "Your recording"
            self.text(label, 96, 280, ACCENT)
        elif self.state == "scoring":
            self.text("Scoring your imitation…", 48, 295)
        elif self.state == "retry":
            self.text("Try that round again", 48, 228)
            self.text("Check your microphone and move a little closer.", 34, 290, MUTED)
            self.text("Press Space for the countdown", 34, 370, ACCENT)
        elif self.state == "result":
            summary = "Practice · No points" if self.is_practice else (
                f"{self.points} {'point' if self.points == 1 else 'points'}"
            )
            self.text(f"{self.animal} · {summary}", 48, 112)
            self.text(f"Target rank {self.rank} of {len(self.results)}", 27, 154, MUTED)
            start = self.result_page * 14
            visible = self.results[start:start + 14]
            rows = math.ceil(len(visible) / 2)
            for left in (100, 520):
                self.text("Animal", 27, 192, MUTED, left, "midleft")
                self.text("Cosine similarity", 27, 192, MUTED, left + 340, "midright")
            for index, (animal, similarity, _) in enumerate(visible):
                column, row = divmod(index, rows)
                left = 100 + 420 * column
                y = 231 + 38 * row
                color = ACCENT if animal == self.animal else FOREGROUND
                self.text(animal, 34, y, color, left, "midleft")
                self.text(f"{similarity:.4f}", 34, y, color, left + 340, "midright")
            label = "final score" if self.round_index == len(self.round_order) else "next round"
            self.text(f"Press Space for the {label}", 34, 522, ACCENT)
            if len(self.results) > 14:
                self.text(f"←  Page {self.result_page + 1} of {math.ceil(len(self.results) / 14)}  →", 27, 562, MUTED)

    def run(self, display):
        clock = pygame.time.Clock()
        viewport = self.screen.get_rect().fit(display.get_rect())
        fitted = pygame.Surface(viewport.size)
        try:
            while True:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                        return
                    if self.state == "team":
                        if event.type == pygame.TEXTINPUT:
                            self.add_team_text(event.text)
                        elif event.type == pygame.KEYDOWN and event.key == pygame.K_BACKSPACE:
                            self.team_name = self.team_name[:-1]
                        elif event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                            self.start_team()
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                        self.on_space()
                    elif event.type == pygame.KEYDOWN:
                        self.on_key(event.key)
                self.update(perf_counter())
                self.draw(perf_counter())
                pygame.transform.smoothscale(self.screen, viewport.size, fitted)
                display.blit(fitted, viewport)
                pygame.display.flip()
                clock.tick(60)
        finally:
            self.close_input()
            sd.stop()
            if self.state == "recording" and self.recording is not None and self.captured_until:
                self.team_run.save_take(self.animal, self.recording[:self.captured_until], self.rate,
                                        error="Game closed during recording.", practice=self.is_practice)


    def on_key(self, key):
        if self.state == "result" and key in (pygame.K_LEFT, pygame.K_RIGHT):
            last = (len(self.results) - 1) // 14
            self.result_page = max(0, min(last, self.result_page + (1 if key == pygame.K_RIGHT else -1)))


def main(game_class=PartyGame, *, sources=None, **game_options):
    print("Loading YAMNet and preparing the practice and scored rounds…", flush=True)
    model = load_model()
    references, durations, _ = reference_embeddings(model, sources)
    pygame.display.init()
    pygame.font.init()
    try:
        display = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        pygame.mouse.set_visible(False)
        display.fill(BACKGROUND)
        screen = pygame.Surface(SCREEN_SIZE)
        pygame.display.set_caption(game_class.title)
        game_class(screen, model, references, durations, **game_options).run(display)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
