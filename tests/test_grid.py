import numpy as np
import pytest

from traktor_beatthis.grid import bridge_fit, fit, reconstruct

T = 1 + np.arange(96) * 0.5


@pytest.mark.parametrize("noise", [0, 0.008])
def test_steady(noise):
    t = T + np.random.default_rng(25).uniform(-noise, noise, len(T))
    p = fit(t, t[::4], 50)
    assert p["status"] == "ready"
    assert p["bpms"] == pytest.approx([120], abs=0.05)


def test_pickup():
    p = fit(T, T[2::4] + 0.015, 50)
    assert p["status"] == "ready" and p["phase"] == 2
    assert p["anchors"][0] == [0, 1.0]


def test_ramp():
    t = np.cumsum(np.linspace(0.55, 0.42, 160))
    p = fit(t, t[::4], 100, 15)
    assert p["residual_ms"]["max"] <= 15 or p["status"] == "review"
    assert len(p["bpms"]) < len(t) / 4
    assert np.all(np.diff(np.array(p["anchors"])[:, 0]) >= 4)


@pytest.mark.parametrize(
    "beats,down",
    [
        ([], []),
        ([1], [1]),
        (T, []),
        (T, T[::3]),
        (np.delete(T, 13), T[::4]),
        (np.insert(T, 13, 7.25), T[::4]),
        (T + np.where(T > 15, 5, 0), T[::4]),
        (np.cumsum([0.5] * 48 + [0.25] * 48), []),
    ],
)
def test_review(beats, down):
    p = fit(beats, down, 60)
    assert p["status"] == "review" and p["warnings"]
    assert len(p["accepted"]) + len(p["excluded"]) == len(beats)


@pytest.mark.parametrize(
    "times", [[0, np.nan], [np.inf], [-1], [2, 1], [0, 0], [50], ["1"], [[1]]]
)
def test_invalid(times):
    with pytest.raises(ValueError):
        fit(times, [], 50)
    with pytest.raises(ValueError):
        fit(T, times, 50)


def test_outlier():
    t = T.copy()
    t[11] += 0.09
    p = fit(t, T[::4], 50)
    assert p["excluded"] == [11]
    assert p["status"] == "review"
    assert p["residual_ms"]["max"] == pytest.approx(90)
    assert np.allclose(reconstruct(p["anchors"]), T)


def test_extra_bar_bridge_retains_raw_indices_and_pickup():
    start, end = T[18], T[34]
    raw = np.r_[T[:19], np.linspace(start, end, 21)[1:-1], T[34:]]
    down = raw[2::4]
    plan = bridge_fit(raw, down, 50, 20, [start, end])
    assert plan["phase"] == 2 and plan["status"] == "review"
    assert plan["grid_to_raw"][18:35] == [18] + [None] * 15 + [38]
    assert plan["excluded"] == list(range(19, 38))
    assert sorted(plan["accepted"] + plan["excluded"]) == list(range(len(raw)))
    assert np.allclose(reconstruct(plan["anchors"]), T)
    assert plan["bpms"] == [120] * 3
    assert plan["residual_ms"]["max"] == 0


@pytest.mark.parametrize("bridge", [[1, 9], [13, 11], [5.1, 13], [5, 49]])
def test_reject_unreliable_bridge(bridge):
    with pytest.raises(ValueError):
        bridge_fit(T, T[::4], 50, 20, bridge)


def test_reject_tempo_change_at_bridge():
    t = T.copy()
    t[32:] = T[32] + np.arange(len(t) - 32) * 0.25
    with pytest.raises(ValueError):
        bridge_fit(t, t[::4], 50, 20, [T[16], T[32]])
