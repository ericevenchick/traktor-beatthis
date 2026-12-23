import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import soundfile as sf


def unused(path):
    if os.path.lexists(path):
        raise FileExistsError(f"Choose a new output; already exists: {path}")


@contextmanager
def publish(path):
    """Link a complete sibling into place; even a racing writer cannot be replaced."""
    unused(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save(path, data):
    with publish(path) as tmp:
        tmp.write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )


def describe(path):
    path = path.resolve(strict=True)
    info = sf.info(path)
    if info.format != "FLAC" or info.frames <= 0:
        raise ValueError("Expected a nonempty FLAC")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "path": str(path),
        "sha256": digest,
        "sample_rate": info.samplerate,
        "duration": info.frames / info.samplerate,
    }


def clicks(audio, sr, samples, phase, gain=1.0):
    t = np.arange(round(0.035 * sr)) / sr
    tones = [
        gain * amp * np.cos(2 * np.pi * hz * t) * np.exp(-125 * t)
        for amp, hz in [(0.23, 940), (0.38, 1760)]
    ]
    for i, start in enumerate(samples):
        tone = tones[(i - phase) % 4 == 0]
        block = audio[start : start + len(tone)]
        block += tone[: len(block), None]


def fixture(folder):
    folder.mkdir(parents=True, exist_ok=True)
    audio, truth = folder / "click.flac", folder / "truth.json"
    unused(truth)
    sr = 48000
    samples, sections = [], []
    time = 1.0
    for bpm in (120, 128, 120):
        sections.append({"index": len(samples), "seconds": time, "bpm": bpm})
        for _ in range(32):
            samples.append(round(time * sr))
            time += 60 / bpm
    signal = np.zeros((round(time * sr), 1))
    clicks(signal, sr, samples, 0)
    with publish(audio) as tmp:
        sf.write(tmp, signal, sr, format="FLAC", subtype="PCM_24")
    beats = [s / sr for s in samples]
    data = {
        "source": describe(audio),
        "samples": samples,
        "sections": sections,
        "beats": beats,
        "downbeats": beats[::4],
    }
    save(truth, data)
    return data


def render(plan, grid, out, click_db=0.0):
    audio_format = out.suffix[1:].upper()
    if audio_format not in {"FLAC", "WAV"}:
        raise ValueError("Choose a .flac or .wav click preview")
    if not len(grid):
        raise ValueError("No supported beats to render")
    with publish(out) as tmp:
        signal, sr = sf.read(plan["source"]["path"], always_2d=True)
        signal *= 0.55
        clicks(
            signal,
            sr,
            np.rint(grid * sr).astype(int),
            plan["phase"],
            10 ** (click_db / 20),
        )
        signal /= max(1, np.max(np.abs(signal)) / 0.95)
        sf.write(tmp, signal, sr, format=audio_format, subtype="PCM_24")
