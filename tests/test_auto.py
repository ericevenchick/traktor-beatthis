import json

import numpy as np
import pytest
import soundfile as sf

from traktor_beatthis import cli
from traktor_beatthis.grid import reconstruct


def bursts(period, starts):
    # Detector picks up eighth notes, shifts half a beat, then returns.
    beats = np.arange(96, dtype=float)
    down = beats[::4]
    for start in starts:
        middle = start + np.array([0.5, 1, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7, 7.5])
        beats = np.r_[beats[beats <= start], middle, beats[beats >= start + 8]]
        down = np.sort(np.r_[down[down != start + 4], start + 4.5])
    return (beats * period + 1).tolist(), (down * period + 1).tolist()


@pytest.mark.parametrize("period", [0.36, 0.5, 0.63])
def test_two_bursts(period):
    beats, down = bursts(period, [16, 60])
    plan = cli.make_plan({"duration": 65}, beats, down, 20, "fixture")
    assert plan["status"] == "review"
    assert plan["options"]["automatic_bridges"] == [
        [1 + period * i, 1 + period * (i + 8)] for i in (16, 60)
    ]
    assert reconstruct(plan["anchors"]) == pytest.approx(1 + np.arange(96) * period)
    assert sorted(plan["accepted"] + plan["excluded"]) == list(range(len(beats)))
    assert plan["grid_to_raw"].count(None) == 14
    assert plan["grid_to_raw"][-1] == len(beats) - 1


@pytest.mark.parametrize(
    "middle",
    [
        [0.25] * 16,  # coherent double time
        [0.4] * 16,  # actual tempo change
        [0.5] * 4 + [2.5] + [0.5] * 3,  # dropped beats
        [0.25] * 4 + [0.5] * 8 + [0.25] * 4,  # fast passage with consistent downbeats
    ],
)
def test_preserve_other_timing(middle):
    beats = np.cumsum([1] + [0.5] * 16 + middle + [0.5] * 32).tolist()
    plan = cli.make_plan({"duration": 50}, beats, beats[::4], 20, "fixture")
    assert plan["schema"] == 1
    assert plan["anchors"][-1][0] == len(beats) - 1


def test_refit_old_plan_automatically(tmp_path):
    audio = tmp_path / "song.flac"
    sf.write(audio, np.zeros(50 * 8000), 8000)
    beats, down = bursts(0.5, [24])
    old = cli.make_plan(cli.describe(audio), beats, down, 20.0, cli.MODEL, auto=False)
    source = tmp_path / "old.json"
    cli.save(source, old)
    assert cli.load(source) == old
    output = tmp_path / "new.json"
    clicks = tmp_path / "check.flac"
    assert (
        cli.main(
            ["refit", str(source), "--out", str(output), "--click-out", str(clicks)]
        )
        == 2
    )
    plan = cli.load(output)
    assert plan["schema"] == 3 and plan["beats"] == beats
    mix, sr = sf.read(clicks)
    assert mix[15 * sr] > 0.35 and mix[int(15.25 * sr)] == 0
    plain = tmp_path / "plain.json"
    assert cli.main(["refit", str(output), "--out", str(plain), "--no-auto"]) == 2
    assert cli.load(plain) == old
    plan["options"]["automatic_bridges"][0][0] += 1
    output.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="inconsistent"):
        cli.load(output)
