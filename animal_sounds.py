"""Record an imitation and compare it with a reference using YAMNet."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np


ROOT = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
MODEL_URL = "https://www.kaggle.com/models/google/yamnet/TensorFlow2/yamnet/1"
MODEL_RATE = 16_000
HOP_SAMPLES = 7_680
WINDOW_SAMPLES = 15_360
MAX_SHIFT = 1  # One YAMNet hop in either direction.
ANIMALS = (
    "Alligator", "Bullfrog", "Chimpanzee", "Elk", "Flamingo", "Fox", "Gibbon",
    "Giraffe", "Koala", "Lemur", "Marmot", "Peacock", "Penguin",
)
PRACTICE_ANIMAL = "Cow"
REFERENCE_ANIMALS = (*ANIMALS, PRACTICE_ANIMAL)
ONSET_FRAME = MODEL_RATE // 50  # 20 ms
ONSET_PREROLL = MODEL_RATE // 10  # 100 ms


def workspace_file(filename):
    path = (ROOT / filename).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError(f"Expected a file inside the workspace: {filename}")
    return path


def decode_audio(path):
    from imageio_ffmpeg import get_ffmpeg_exe

    command = [get_ffmpeg_exe(), "-nostdin", "-v", "info", "-i", str(path),
               "-map", "0:a:0", "-af", "aresample=16000:first_pts=0",
               "-ac", "1", "-ar", str(MODEL_RATE), "-f", "f32le", "pipe:1"]
    result = subprocess.run(command, capture_output=True)
    log = result.stderr.decode(errors="replace")
    if result.returncode:
        details = log.strip().splitlines()
        raise ValueError(f"Could not decode {path.name}: {details[-1] if details else 'FFmpeg returned no details'}")
    # FFmpeg reports the input container's playback duration, including quiet edges.
    match = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", log)
    duration = None
    if match:
        hours, minutes, seconds = map(float, match.groups())
        duration = hours * 3600 + minutes * 60 + seconds
    return np.frombuffer(result.stdout, dtype="<f4"), duration


def prepare_audio(samples, length):
    """Standardize peak level while keeping the video timeline."""
    samples = np.asarray(samples[:length], dtype=np.float32)
    if samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("No usable audio. Check the source or try another recording.")
    samples = samples - np.mean(samples)
    frame_size = MODEL_RATE // 50
    frames = np.pad(samples, (0, -len(samples) % frame_size)).reshape(-1, frame_size)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    if rms.max() < 0.003:
        raise ValueError("Audio is too quiet. Check the source or try again closer to the microphone.")
    samples *= 0.9 / np.max(np.abs(samples))
    return np.pad(samples, (0, length - len(samples)))


def load_model():
    # Keep downloaded weights and Hub's temporary download files in the workspace.
    cache = ROOT / ".yamnet-cache"
    if not cache.resolve().is_relative_to(ROOT):
        raise ValueError("YAMNet cache must be inside the workspace.")
    cache.mkdir(exist_ok=True)
    cache_path = str(cache)
    if os.name == "nt" and not cache_path.isascii():
        # TensorFlow 2.16's Windows file API can reject non-ASCII paths.
        import ctypes

        short_path = ctypes.create_unicode_buffer(32768)
        length = ctypes.windll.kernel32.GetShortPathNameW(cache_path, short_path, len(short_path))
        if not 0 < length < len(short_path) or not short_path.value.isascii():
            raise RuntimeError("TensorFlow needs an ASCII workspace path or a Windows short path.")
        cache_path = short_path.value
    os.environ["TFHUB_CACHE_DIR"] = cache_path
    import tensorflow_hub as hub

    return hub.load(MODEL_URL)


def call_onset(samples):
    """Find the first sustained rise above the clip's background level."""
    frames = np.pad(samples, (0, -len(samples) % ONSET_FRAME)).reshape(-1, ONSET_FRAME)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    background = np.percentile(rms, 20)
    threshold = max(background * 2.5, rms.max() * 0.18)
    loud = rms >= threshold
    sustained = np.flatnonzero(loud[:-1] & loud[1:])
    if sustained.size:
        return int(sustained[0]) * ONSET_FRAME
    # Keep short calls eligible. If no rise stands out, preserve the original start.
    peaks = np.flatnonzero(loud)
    return int(peaks[0]) * ONSET_FRAME if peaks.size else 0


def window_embeddings(model, samples, *, advance=0):
    """Normalize each YAMNet vector and zero out quiet windows."""
    onset = call_onset(samples)
    origin = onset - ONSET_PREROLL + advance
    start = max(0, origin)
    leading_pad = max(0, -origin)
    samples = np.pad(samples[start:], (leading_pad, 0))
    _, frames, _ = model(samples)
    frames = np.asarray(frames)
    norms = np.linalg.norm(frames, axis=1)
    if not np.isfinite(norms).all() or not np.any(norms > 0):
        raise ValueError("YAMNet returned an unusable embedding.")
    padding = max(0, (len(frames) - 1) * HOP_SAMPLES + WINDOW_SAMPLES - len(samples))
    padded = np.pad(samples, (0, padding))
    rms = np.array([
        np.sqrt(np.mean(padded[start:start + WINDOW_SAMPLES] ** 2))
        for start in range(0, len(frames) * HOP_SAMPLES, HOP_SAMPLES)
    ])
    active = (rms >= rms.max() * 0.1) & (norms > 0)
    return np.divide(frames, norms[:, None], out=np.zeros_like(frames), where=active[:, None])


def aligned_similarity(reference, attempt, *, shifts=(0, -MAX_SHIFT, MAX_SHIFT)):
    """Maximize mean window cosine over small global shifts.

    An active window with no counterpart contributes zero. Quiet pairs are skipped.
    """
    reference_active = np.any(reference, axis=1)
    attempt_active = np.any(attempt, axis=1)
    best = (-math.inf, 0)
    for shift in shifts:
        reference_start = max(0, -shift)
        attempt_start = max(0, shift)
        overlap = max(0, min(len(reference) - reference_start, len(attempt) - attempt_start))
        ref_slice = slice(reference_start, reference_start + overlap)
        attempt_slice = slice(attempt_start, attempt_start + overlap)
        matched_active = np.count_nonzero(reference_active[ref_slice] & attempt_active[attempt_slice])
        active = np.count_nonzero(reference_active) + np.count_nonzero(attempt_active) - matched_active
        if active:
            similarity = float(np.clip(np.sum(reference[ref_slice] * attempt[attempt_slice]) / active, -1, 1))
            if similarity > best[0]:
                best = similarity, shift
    return best


def score_attempt(model, references, target, samples, length):
    attempt = window_embeddings(model, prepare_audio(samples, length))
    scores = {animal: aligned_similarity(frames, attempt) for animal, frames in references.items()
              if animal != PRACTICE_ANIMAL or target == PRACTICE_ANIMAL}
    ranking = sorted(scores, key=lambda animal: -scores[animal][0])
    # Equal similarities share a rank, so ties do not depend on animal order.
    rank = 1 + sum(score > scores[target][0] for score, _ in scores.values())
    return [(animal, *scores[animal]) for animal in ranking], rank, max(0, 3 - rank)


def reference_embeddings(model, sources=None):
    if sources is None:
        sources = {animal: workspace_file(animal + ".mp4") for animal in REFERENCE_ANIMALS}
    animals = tuple(sources)
    fingerprints = {animal: [info.st_size, info.st_mtime_ns]
                    for animal, path in sources.items() for info in [path.stat()]}
    key = json.dumps([3, MODEL_URL, animals, fingerprints], sort_keys=True)
    cache = ROOT / ".yamnet-cache" / "reference-embeddings.npz"
    if not cache.resolve().is_relative_to(ROOT):
        raise ValueError("Reference cache must stay inside the workspace.")
    try:
        with np.load(cache, allow_pickle=False) as saved:
            if saved["key"].item() == key:
                return ({animal: saved[f"embedding_{index}"] for index, animal in enumerate(animals)},
                        dict(zip(animals, saved["durations"])), True)
    except (OSError, ValueError, KeyError):
        pass

    embeddings = {}
    durations = {}
    for animal, path in sources.items():
        try:
            samples, duration = decode_audio(path)
            if not duration:
                raise ValueError("Could not determine playback duration.")
            embeddings[animal] = window_embeddings(model, prepare_audio(samples, round(duration * MODEL_RATE)))
            durations[animal] = duration
        except (OSError, RuntimeError, ValueError) as error:
            raise ValueError(f"Reference clip {path.name}: {error}") from error
    with NamedTemporaryFile(dir=cache.parent, suffix=".npz", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        arrays = {f"embedding_{index}": embeddings[animal] for index, animal in enumerate(animals)}
        np.savez_compressed(temporary_path, key=key, durations=list(durations.values()), **arrays)
        temporary_path.replace(cache)
    finally:
        temporary_path.unlink(missing_ok=True)
    return embeddings, durations, False


def record(seconds, device):
    import sounddevice as sd
    from scipy.signal import resample_poly

    try:
        rate = round(sd.query_devices(device, "input")["default_samplerate"])
        print(f"Recording for {seconds:g} seconds…", flush=True)
        samples = sd.rec(round(seconds * rate), samplerate=rate, channels=1,
                         dtype="float32", device=device)
        status = sd.wait()
        if status:
            raise RuntimeError(f"Recording was interrupted ({status}). Try again.")
    except sd.PortAudioError as error:
        raise RuntimeError(f"Microphone access failed: {error}") from error
    finally:
        sd.stop()
    divisor = math.gcd(rate, MODEL_RATE)
    return resample_poly(samples[:, 0], MODEL_RATE // divisor, rate // divisor)


def play(samples, device):
    import sounddevice as sd
    from scipy.signal import resample_poly

    try:
        rate = round(sd.query_devices(device, "output")["default_samplerate"])
        divisor = math.gcd(rate, MODEL_RATE)
        output = resample_poly(samples, rate // divisor, MODEL_RATE // divisor)
        sd.play(np.clip(output, -1, 1), samplerate=rate, device=device, blocking=True)
    except sd.PortAudioError as error:
        raise RuntimeError(f"Audio playback failed: {error}") from error
    finally:
        sd.stop()


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("Expected a finite duration greater than zero.")
    return seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("devices", help="List audio input and output devices")
    check = commands.add_parser("audio-check", help="Record briefly and play the result")
    check.add_argument("--seconds", type=positive_seconds, default=3)
    check.add_argument("--input-device", type=int)
    check.add_argument("--output-device", type=int)
    compare = commands.add_parser("compare", help="Compare a recording with a reference video")
    compare.add_argument("reference")
    compare.add_argument("--sample", help="Use an existing audio file instead of the microphone")
    compare.add_argument("--listen", action="store_true", help="Play the reference before recording")
    compare.add_argument("--timings", action="store_true", help="Show model and scoring timings")
    compare.add_argument("--input-device", type=int)
    compare.add_argument("--output-device", type=int)
    args = parser.parse_args()

    try:
        if args.command == "devices":
            import sounddevice as sd

            print(sd.query_devices())
            return
        if args.command == "audio-check":
            input("Press Enter, then speak into the microphone. ")
            attempt = record(args.seconds, args.input_device)
            peak = float(np.max(np.abs(attempt)))
            print(f"Captured {attempt.size} samples at {MODEL_RATE} Hz (peak {peak:.4f}).")
            print("Playing back the recording…", flush=True)
            play(attempt, args.output_device)
            print("Playback completed.")
            if peak < 0.003:
                raise ValueError("Little or no microphone signal. Check the input and try again.")
            return

        target = next((animal for animal in REFERENCE_ANIMALS
                       if args.reference.casefold() in (animal.casefold(), (animal + ".mp4").casefold())), None)
        if target is None:
            parser.error("Choose a reference from " + ", ".join(REFERENCE_ANIMALS))
        sample_path = workspace_file(args.sample) if args.sample else None
        print("Loading YAMNet and preparing the reference sounds…", flush=True)
        load_start = perf_counter()
        model = load_model()
        reference_start = perf_counter()
        references, durations, cache_hit = reference_embeddings(model)
        reference_end = perf_counter()
        seconds = durations[target]
        length = round(seconds * MODEL_RATE)
        if args.listen:
            samples, _ = decode_audio(workspace_file(target + ".mp4"))
            play(prepare_audio(samples, length), args.output_device)
        if sample_path is not None:
            attempt, _ = decode_audio(sample_path)
        else:
            input("Press Enter to start recording your imitation. ")
            attempt = record(seconds, args.input_device)
        score_start = perf_counter()
        results, rank, points = score_attempt(model, references, target, attempt, length)
        score_end = perf_counter()
        for animal, similarity, shift in results:
            print(f"{animal:8} {similarity:.4f}  (shift after onset alignment {shift * HOP_SAMPLES / MODEL_RATE:+.2f} s)")
        suffix = "Practice round" if target == PRACTICE_ANIMAL else f"Points: {points}"
        print(f"{target} ranked {rank} of {len(results)}. {suffix}")
        if args.timings:
            print(f"Model load: {reference_start - load_start:.2f} s")
            source = "cached" if cache_hit else "computed"
            print(f"Reference embeddings ({source}): {reference_end - reference_start:.2f} s")
            print(f"Attempt scoring: {score_end - score_start:.2f} s")
    except (OSError, RuntimeError, ValueError, EOFError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
