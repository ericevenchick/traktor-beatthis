import json
import unicodedata
import warnings

import numpy as np
import pytest
import soundfile as sf

from traktor_beatthis import cli
from traktor_beatthis.audio import publish
from traktor_beatthis.grid import reconstruct
from traktor_beatthis.location import unique_match


def run(*args):
    return cli.main(list(map(str, args)))


def test_detect_only_filters_torchaudio_migration_notice():
    notice = (
        "In 2.9, this function's implementation will be changed to use "
        "torchaudio.load_with_torchcodec` under the hood."
    )

    def model(_):
        for message in (notice, "Decoder issue"):
            warnings.warn_explicit(
                message, UserWarning, "utils.py", 213, module="torchaudio._backend.utils"
            )
        warnings.warn(notice, UserWarning, stacklevel=1)
        return [], []

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        cli.detect("song.flac", model)
        warnings.warn_explicit(
            notice, UserWarning, "utils.py", 213, module="torchaudio._backend.utils"
        )
    assert [str(w.message) for w in seen] == ["Decoder issue", notice, notice]


@pytest.fixture
def song(tmp_path):
    folder = tmp_path / "Vérse 1"
    assert run("fixture", "--out", folder) == 0
    plan = folder / "song.json"
    assert run("refit", folder / "truth.json", "--out", plan) == 0
    return plan


@pytest.mark.parametrize("extension", ["flac", "wav"])
def test_truth(song, tmp_path, extension):
    data = cli.load(song)
    grid = reconstruct(data["anchors"])
    assert len(grid) == 96
    assert data["bpms"] == [120, 128, 120]
    assert data["anchors"][:-1] == [[0, 1], [32, 17], [64, 32]]
    assert max(abs(grid - data["beats"])) < 0.001
    y, sr = sf.read(data["source"]["path"])
    assert sr == 48000 and len(y) == 48 * sr and not y[:sr].any()
    peaks = y[np.rint(grid * sr).astype(int)]
    assert min(peaks[::4]) > max(peaks[1::4]) > 0
    out = tmp_path / f"preview.{extension}"
    assert run("preview", song, "--click-out", out) == 0
    assert sf.info(out).format == extension.upper()
    assert sf.info(out).subtype == "PCM_24"
    mix, _ = sf.read(out)
    assert not mix[:sr].any() and max(abs(mix)) <= 0.951
    assert run("preview", song, "--click-out", out) == 1
    assert run("fixture", "--out", song.parent) == 1


def test_no_manual_bridge(song, tmp_path):
    out = tmp_path / "manual.json"
    assert run("refit", song, "--bridge", "5", "13", "--out", out) == 1
    assert not out.exists()


def test_legacy_bridge_review_and_preview(song, tmp_path):
    out = tmp_path / "bridged.json"
    raw = cli.load(song)
    legacy = cli.make_plan(
        raw["source"],
        raw["beats"],
        raw["downbeats"],
        20.0,
        raw["model"],
        legacy_bridge=[5.0, 13.0],
    )
    cli.save(out, legacy)
    refit = tmp_path / "refit.json"
    assert run("refit", out, "--out", refit) == 0
    assert cli.load(refit) == raw
    data = cli.load(out)
    assert data["schema"] == 2 and data["beats"] == cli.read(song)["beats"]
    assert data["downbeats"] == cli.read(song)["downbeats"]
    preview = tmp_path / "preview.flac"
    assert run("preview", out, "--click-out", preview) == 2
    assert sf.info(preview).frames == 48 * 48000
    assert (
        run("export", out, "--collection", "unused", "--out", tmp_path / "grid.nml")
        == 2
    )
    data["status"] = "ready"
    out.write_text(json.dumps(data))
    assert run("preview", out) == 1


def test_analyze_uses_fit_for_clicks(tmp_path, monkeypatch):
    audio = tmp_path / "source.flac"
    sf.write(audio, np.zeros(8 * 8000), 8000)
    t = 1 + np.arange(12) * 0.5
    t[3] += 0.012
    monkeypatch.setattr(cli, "detect", lambda _: (t.tolist(), t[::4].tolist()))
    plan = tmp_path / "plan.json"
    assert run("analyze", audio, "--out", plan) == 0
    wav = tmp_path / "preview.wav"
    assert run("preview", plan, "--click-out", wav) == 0
    mix, _ = sf.read(wav)
    assert mix[20000] > 0.2 and mix[19999] == 0
    assert mix[8000] > mix[20000]
    audio.write_bytes(audio.read_bytes() + b"changed")
    assert run("preview", plan) == 1


def test_malformed(song):
    data = cli.read(song)
    for key, value in (
        ("schema", 2),
        ("anchors", list(enumerate(data["beats"]))),
        ("phase", 1),
        ("bpms", [120]),
        ("beats", [0, 0]),
        ("source", {}),
    ):
        song.write_text(json.dumps({**data, key: value}))
        assert run("preview", song) == 1
    song.write_text("{")
    assert run("preview", song) == 1


def test_export_gate(song, tmp_path):
    collection = tmp_path / "baseline.nml"
    original = b'<NML><UNKNOWN/><ENTRY LOCKED="1"><CUE_V2 NAME="Verse" HOTCUE="2"/><CUE_V2 HOTCUE="2"/></ENTRY></NML>'
    collection.write_bytes(original)
    audio = song.parent / "click.flac"
    before = audio.read_bytes()
    out = tmp_path / "candidate.nml"
    for flags in ([], ["--replace-grid"], []):
        assert (
            run("export", song, "--collection", collection, "--out", out, *flags) == 1
        )
        assert not out.exists()
    out.symlink_to(collection)
    assert run("export", song, "--collection", collection, "--out", out) == 1
    assert run("preview", song, "--click-out", audio) == 1
    assert collection.read_bytes() == original and audio.read_bytes() == before


def test_review_export(tmp_path, monkeypatch):
    audio = tmp_path / "blank.flac"
    sf.write(audio, np.zeros(16000), 8000)
    monkeypatch.setattr(cli, "detect", lambda _: ([], []))
    plan = tmp_path / "plan.json"
    assert run("analyze", audio, "--out", plan) == 2
    assert run("preview", plan) == 2
    assert (
        run("export", plan, "--collection", "unused", "--out", tmp_path / "candidate")
        == 2
    )


def test_atomic(tmp_path):
    path = tmp_path / "output"
    with pytest.raises(KeyboardInterrupt), publish(path) as tmp:
        tmp.write_bytes(b"partial")
        raise KeyboardInterrupt
    assert not list(tmp_path.iterdir())
    with pytest.raises(FileExistsError), publish(path) as tmp:
        tmp.write_bytes(b"complete")
        path.write_bytes(b"racer")
    assert path.read_bytes() == b"racer"


def test_locations():
    path = "/Música A/track 1.flac"
    source = ("disk", path)
    choices = [
        ("backup", path),
        ("disk", "/B/track 1.flac"),
        ("disk", unicodedata.normalize("NFD", path)),
    ]
    assert unique_match(source, choices) == 2
    with pytest.raises(ValueError):
        unique_match(source, choices + [source])
    with pytest.raises(ValueError):
        unique_match(source, choices[:2])
