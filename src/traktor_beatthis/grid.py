"""Fit beat-index -> seconds. Anchor indices always refer to the raw array."""

import itertools

import numpy as np


def detections(values, duration):
    a = np.asarray(values)
    if (
        a.ndim != 1
        or a.dtype.kind not in "fiu"
        or not np.isfinite(a).all()
        or np.any(a < 0)
        or np.any(a >= duration)
        or np.any(np.diff(a.astype(float)) <= 0)
    ):
        raise ValueError("Expected finite increasing timestamps in [0, duration)")
    return a.astype(float)


def reconstruct(anchors):
    if not anchors:
        return np.array([])
    indices, times = zip(*anchors)
    return np.interp(np.arange(indices[-1] + 1), indices, times)


def simplify(t, keep, phase, tolerance):
    n = len(t)
    if n < 2:
        return []
    # Long-baseline median slopes resist jitter and isolated timing errors.
    x = np.arange(n)
    accepted = x[keep]
    span = len(accepted) // 2
    left, right = accepted[:-span], accepted[span:]
    slope = np.median((t[right] - t[left]) / (right - left))
    line = slope * x + np.median((t - slope * x)[keep])
    if np.max(abs(line - t)[keep]) <= tolerance and line[0] >= 0:
        return [[0, round(float(line[0]), 9)], [n - 1, round(float(line[-1]), 9)]]

    # Split chords where error persists on neighboring beats. Prefer a nearby
    # downbeat when it explains almost as much error as the strongest split.
    knots = {0, n - 1}
    pending = [(0, n - 1)]
    while pending:
        a, b = pending.pop()
        if b - a < 8:
            continue
        local = x[a : b + 1]
        error = t[a : b + 1] - np.linspace(t[a], t[b], b - a + 1)
        error[~keep[local]] = 0
        if max(abs(error)) <= tolerance:
            continue
        score = np.minimum(
            abs(error), abs(np.convolve(error, [0.25, 0.5, 0.25], "same"))
        )
        score[:4] = score[-4:] = 0
        score[(local - phase) % 4 == 0] *= 1.08
        k = int(np.argmax(score))
        if score[k] <= tolerance * 0.8:
            continue
        i = a + k
        knots.add(i)
        pending.extend([(a, i), (i, b)])
    return [[i, round(float(t[i]), 9)] for i in sorted(knots)]


def fit(beats, downbeats, duration, target_ms=20.0):
    if type(target_ms) not in (int, float) or not 0 < target_ms <= 100:
        raise ValueError("target-ms must be in (0, 100]")
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid audio duration")
    t = detections(beats, duration)
    down = detections(downbeats, duration)
    tol = target_ms / 1000
    warnings = []

    def warn(time, reason):
        warnings.append({"seconds": float(time), "reason": reason})

    n = len(t)
    aligned = []
    for d in down:
        j = int(np.searchsorted(t, d))
        i = min(
            range(max(0, j - 1), min(n, j + 1)),
            key=lambda k: abs(t[k] - d),
            default=None,
        )
        if i is None or abs(t[i] - d) > 0.07 or aligned[-1:] == [i]:
            warn(d, "Unmatched or duplicate downbeat")
        else:
            aligned.append(i)
    if n < 8 or len(aligned) < 2:
        warn(t[0] if n else 0, "Insufficient beat or downbeat evidence for 4/4")
    phase = int(np.argmax(np.bincount(np.array(aligned, dtype=int) % 4, minlength=4)))
    if aligned and (aligned[0] >= 4 or n - aligned[-1] > 4):
        warn(
            t[0] if aligned[0] >= 4 else t[aligned[-1]],
            "Missing downbeat evidence at track edge",
        )
    for j, i in enumerate(aligned):
        if i % 4 != phase or (j and i - aligned[j - 1] != 4):
            warn(t[i], "Inconsistent 4/4 or missing downbeat; check phase")

    keep = np.ones(n, dtype=bool)
    intervals = np.diff(t)
    for i, delta in enumerate(intervals):
        if delta > 2:
            warn(t[i], "Long gap; verify beat count and phase")
        if delta < 0.2:
            warn(t[i], "Very short interval; possible doubled detection")
        if i and max(delta / intervals[i - 1], intervals[i - 1] / delta) >= 1.5:
            warn(
                t[i],
                "Possible dropped/doubled beat or half/double tempo; check subsequent indices",
            )
    for i in range(2, n - 2):
        left, right = intervals[i - 1 : i + 1]
        baseline = (intervals[i - 2] + intervals[i + 1]) / 2
        if (
            abs(left - right) / 2 > tol
            and abs((left + right) / 2 - baseline) < tol / 2
            and abs(intervals[i - 2] - intervals[i + 1]) < tol
            and keep[i - 1]
        ):
            keep[i] = False
            warn(t[i], "Isolated timing outlier excluded from fit")

    anchors = simplify(t, keep, phase, tol)
    if anchors and anchors[-1][1] >= duration:
        anchors[-1][1] = float(t[-1])
    grid = reconstruct(anchors)
    bpms = []
    for (a, start), (b, end) in itertools.pairwise(anchors):
        if end <= start:
            raise ValueError("Collapsed anchor times after rounding")
        bpms.append(60 * (b - a) / (end - start))
    residual = None
    if len(grid):
        errors = abs(t - grid) * 1000
        residual = dict(
            zip(("median", "p95", "max"), np.percentile(errors, [50, 95, 100]).tolist())
        )
        if errors[keep].max() > target_ms + 1e-7:
            warn(
                t[np.argmax(errors * keep)],
                "Residual exceeds target after reconstruction",
            )
    return {
        "phase": phase,
        "aligned_downbeats": aligned,
        "accepted": np.flatnonzero(keep).tolist(),
        "excluded": np.flatnonzero(~keep).tolist(),
        "anchors": anchors,
        "bpms": bpms,
        "residual_ms": residual,
        "warnings": warnings,
        "status": "review" if warnings else "ready",
    }
