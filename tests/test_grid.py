import numpy as np
import pytest

from traktor_beatthis.grid import fit, reconstruct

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
