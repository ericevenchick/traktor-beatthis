import json

import numpy as np
import pytest
import soundfile as sf

from traktor_beatthis import adapter, cli
from traktor_beatthis.grid import phase_conflicts, reconstruct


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


@pytest.mark.parametrize("extra", [1.92, 2.08])
def test_close_peak_removal_preserves_evidence(extra, tmp_path):
    audio = tmp_path / "input.flac"
    sf.write(audio, np.zeros(20 * 8000), 8000)
    pulse = np.arange(0.5, 20, 0.5)
    beats = sorted([*pulse.tolist(), extra])
    plan = cli.make_plan(
        cli.describe(audio), beats, pulse[::4].tolist(), 20.0, cli.MODEL
    )
    assert plan["schema"] == 4
    assert plan["status"] == "review"
    assert plan["excluded"] == [beats.index(extra)]
    assert plan["beats"] == beats
    assert [beats[i] for i in plan["grid_to_raw"]] == pulse.tolist()
    assert plan["residual_ms"]["max"] == 0
    path = tmp_path / "plan.json"
    cli.save(path, plan)
    assert cli.load(path) == plan


def test_close_peaks_with_ambiguous_timing_or_downbeat_stay():
    pulse = np.arange(0.5, 20, 0.5).tolist()
    for pair, down in [
        ([1.96, 2.04], pulse[::4]),
        ([1.92, 2.0], sorted([*pulse[::4], 1.92])),
    ]:
        beats = pulse[:3] + pair + pulse[4:]
        plan = cli.make_plan({"duration": 20}, beats, down, 20.0, cli.MODEL)
        assert plan["schema"] == 1 and plan["status"] == "review"


def test_phase_disagreement_is_separate_from_pulse(tmp_path, capsys):
    beats = np.arange(0, 60, 0.5).tolist()
    down = beats[:64:4] + beats[66::4]
    plan = cli.make_plan({"duration": 60}, beats, down, 20.0, cli.MODEL)
    assert plan["residual_ms"]["max"] == 0
    assert phase_conflicts(plan) == [(33.0, 59.0)]
    cli.summary(plan)
    text = capsys.readouterr().out
    assert "33.000–59.000" in text and text.count("Inconsistent 4/4") == 0
    with pytest.raises(adapter.Skip, match="Steady tempo"):
        adapter.install_sections(plan)


def test_half_bar_conflict_keeps_tempo_and_pickup(capsys):
    beats = [i * 0.5 for i in range(63)] + [31.5 + i * 0.48 for i in range(58)]
    down = beats[1:18:4] + beats[19:32:2] + beats[35:96:4] + beats[97::4]
    plan = cli.make_plan({"duration": 60}, beats, down, 20.0, cli.MODEL)
    assert plan["phase"] == 3 and plan["status"] == "review"
    sections = adapter.install_sections(plan)
    assert sections[0] == pytest.approx((1.5, 120))
    assert sections[1] == pytest.approx((31.5, 125))
    assert "two beats off" in capsys.readouterr().out


@pytest.mark.parametrize("problem", ["gap", "odd", "timing"])
def test_half_bar_warning_does_not_mask_other_problems(problem):
    beats = [i * 0.5 for i in range(64)] + [32 + i * 0.48 for i in range(56)]
    down = beats[:64:4] + beats[66::4]
    if problem == "gap":
        down.pop(5)
    elif problem == "odd":
        down[5] = beats[21]
    else:
        beats[21] += 0.05
    plan = cli.make_plan({"duration": 60}, beats, down, 20.0, cli.MODEL)
    assert phase_conflicts(plan)
    with pytest.raises(adapter.Skip):
        adapter.install_sections(plan)


def test_duplicate_and_bridge_share_raw_mapping():
    beats, down = bursts(0.5, [32])
    beats.insert(3, 2.42)
    plan = cli.make_plan({"duration": 50}, beats, down, 20.0, cli.MODEL)
    assert plan["options"]["duplicate_indices"] == [3]
    assert plan["options"]["automatic_bridges"] == [[17.0, 21.0]]
    assert plan["grid_to_raw"].count(None) == 7
    assert sorted(plan["accepted"] + plan["excluded"]) == list(range(len(beats)))
    assert plan["grid_to_raw"][-1] == len(beats) - 1
