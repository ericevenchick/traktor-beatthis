import json

import soundfile as sf

from traktor_beatthis import cli
from traktor_beatthis.audio import fixture


def test_list_only_selected(tmp_path, monkeypatch, capsys):
    selected = tmp_path / "Live music"
    selected.mkdir()
    song = selected / "Live drums.FLAC"
    song.touch()
    (selected / "Other.flac").touch()
    (selected / "skip.wav").touch()
    (selected / "nested").mkdir()
    (selected / "nested" / "hidden.flac").touch()
    (selected / "alias.flac").symlink_to(song)
    (tmp_path / "outside.flac").touch()
    monkeypatch.setattr(cli, "load_model", lambda: pytest_fail())
    assert cli.main(["--bulk", str(selected), "--list"]) == 0
    text = capsys.readouterr().out
    assert "Selected 2" in text and "Live drums" in text and "Other" in text
    assert "hidden" not in text and "outside" not in text
    assert cli.main(["--bulk", str(selected / "Live*"), "--list"]) == 0
    assert "Selected 1" in capsys.readouterr().out
    assert cli.main(["--bulk", str(selected / "**/*.flac")]) == 2
    assert cli.main(["--bulk", str(selected / "absent*")]) == 2


def pytest_fail():
    raise AssertionError("Unexpected model load")


def test_bulk_one_model_and_per_track_results(tmp_path, monkeypatch):
    data = fixture(tmp_path)
    for name, rate in (("steady", 44100), ("silence", 32000)):
        sf.write(tmp_path / f"{name}.flac", [0.0] * (rate * 10), rate)
    (tmp_path / "bad.flac").write_bytes(b"bad")
    out = tmp_path / "results"
    calls = []

    def model(signal, sample_rate):
        calls.append({48000: "click", 44100: "steady", 32000: "silence"}[sample_rate])
        if calls[-1] == "steady":
            return data["beats"][:16], data["downbeats"][:4]
        if calls[-1] == "silence":
            return [], []
        return data["beats"], data["downbeats"]

    def load():
        calls.append("load")
        return model

    monkeypatch.setattr(cli, "load_model", load)
    args = ["--bulk", str(tmp_path), "--out", str(out)]
    assert cli.main(args) == 1
    assert calls == ["load", "click", "silence", "steady"]
    results = json.loads((out / "results.json").read_text())
    assert [r["status"] for r in results] == ["error", "ready", "review", "steady"]
    for row in results[1:]:
        assert cli.load(out / row["plan"])["source"]["path"] == row["path"]
    assert cli.main(args) == 1
    assert calls.count("load") == 1
