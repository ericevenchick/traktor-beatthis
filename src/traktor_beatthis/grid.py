"""Fit beat-index -> seconds. Bridged plans explicitly map indices to raw beats."""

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


def residuals(errors):
    return dict(
        zip(("median", "p95", "max"), np.percentile(errors, [50, 95, 100]).tolist())
    )


def duplicate_indices(t, down):
    """Drop one close peak only when the surrounding pulse clearly favors its neighbor."""
    intervals = np.diff(t)
    removed = []
    for i in np.flatnonzero(intervals < 0.12).tolist():
        if i < 3 or i + 4 >= len(t) or (removed and i - removed[-1] < 4):
            continue
        context = intervals[[i - 3, i - 2, i + 2, i + 3]]
        period = np.median(context)
        if intervals[i] > 0.25 * period or max(abs(context - period)) > 0.1 * period:
            continue
        # Both neighboring intervals should agree after dropping the loser.
        scores = [
            max(abs(t[j] - t[i - 1] - period), abs(t[i + 2] - t[j] - period))
            for j in (i, i + 1)
        ]
        if min(scores) > 0.08 * period or abs(scores[0] - scores[1]) < 0.05 * period:
            continue
        loser = i + int(scores[1] > scores[0])
        if np.any(abs(down - t[loser]) <= 0.07):
            continue
        removed.append(loser)
    return removed


def remap_detections(result, t, removed):
    """Translate cleaned positions back to original evidence, including bridged spans."""
    raw = np.delete(np.arange(len(t)), removed).tolist()
    mapping = result.get("grid_to_raw", range(len(raw)))
    result["grid_to_raw"] = [None if i is None else raw[i] for i in mapping]
    for key in ("aligned_downbeats", "accepted", "excluded"):
        result[key] = [raw[i] for i in result[key]]
    result["excluded"] = sorted(result["excluded"] + removed)
    result["status"] = "review"
    for i in removed:
        result["warnings"].append(
            {
                "seconds": float(t[i]),
                "reason": "Duplicate peak excluded; neighboring beats support one pulse",
            }
        )
    result["warnings"].sort(key=lambda w: w["seconds"])


def phase_conflicts(plan):
    """Locate sustained half-bar disagreements without changing the beat count."""
    mapping = plan.get("grid_to_raw", range(len(plan["beats"])))
    aligned = set(plan["aligned_downbeats"])
    indices = [i for i, raw in enumerate(mapping) if raw in aligned]
    runs = []
    for _, group in itertools.groupby(
        enumerate(indices), lambda pair: pair[1] - 4 * pair[0]
    ):
        run = [i for _, i in group]
        if len(run) >= 5:
            runs.append(run)
    if not any(run[0] % 4 == plan["phase"] for run in runs):
        return []
    return [
        (plan["beats"][mapping[run[0]]], plan["beats"][mapping[run[-1]]])
        for run in runs
        if (run[0] - plan["phase"]) % 4 == 2
    ]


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
        residual = residuals(errors)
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


def bridge_bounds(t, down, bridge):
    start, end = bridge
    if not start < end or start not in down or end not in down:
        raise ValueError("Choose two increasing detected downbeat times in seconds")
    left, right = map(int, np.searchsorted(t, [start, end]))
    if left < 8 or right + 8 >= len(t) or t[left] != start or t[right] != end:
        raise ValueError(
            "Need exact beat endpoints and two bars of context on each side"
        )

    # Demand independent agreement on the beat count and phase. Don't force
    # a whole-bar interpretation on a tempo change or a gap in the evidence.
    counts = []
    for edge in (t[left - 8 : left + 1], t[right : right + 9]):
        period = (edge[-1] - edge[0]) / 8
        estimate = (end - start) / period
        count = round(estimate)
        if (
            not np.array_equal(down[(down >= edge[0]) & (down <= edge[-1])], edge[::4])
            or np.max(abs(np.diff(edge) / period - 1)) > 0.15
            or abs(estimate - count) > 0.35
            or count % 4
            or not 4 <= count <= 32
        ):
            raise ValueError(
                "Surrounding tempo and downbeats do not support a short whole-bar bridge"
            )
        counts.append(count)
    if counts[0] != counts[1]:
        raise ValueError("Different beat counts predicted on either side")
    return left, right, count


def find_bridges(t, down):
    """Find short subdivision bursts that also disrupt the downbeat pattern."""
    intervals = np.diff(t)
    bridges = []
    next_left = 8
    for j, start in enumerate(down):
        left = int(np.searchsorted(t, start))
        if left < next_left or left + 12 >= len(t) or t[left] != start:
            continue
        period = (start - t[left - 8]) / 8
        if min(intervals[left : left + 4]) > 0.65 * period:
            continue
        for end in down[j + 1 :]:
            if end - start > 32.35 * period:
                break
            try:
                _, right, count = bridge_bounds(t, down, (start, end))
            except ValueError:
                continue
            ratios = intervals[left:right] * count / (end - start)
            half = (ratios >= 0.35) & (ratios <= 0.65)
            regular = (ratios >= 0.8) & (ratios <= 1.2)
            # A coherent faster groove can be intentional. Require a mixture
            # of half-beats and regular beats plus conflicting bar evidence.
            if (
                right - left <= count
                or half.sum() < 2
                or not half[-4:].any()
                or regular.sum() < 4
                or not (half | regular).all()
            ):
                continue
            interior = down[(down > start) & (down < end)]
            if np.array_equal(interior, t[left + 4 : right : 4]):
                continue
            if not len(interior):
                continue
            offsets = (interior - start) * count / (end - start)
            if not np.any(abs(offsets - 4 * np.rint(offsets / 4)) > 0.25):
                continue
            bridges.append([float(start), float(end)])
            next_left = right + 8
            break
    return bridges


def bridge_fit(beats, downbeats, duration, target_ms, bridge):
    """Propose whole bars between two observed downbeats, always for review."""
    return fit_bridges(beats, downbeats, duration, target_ms, [bridge])


def fit_bridges(beats, downbeats, duration, target_ms, bridges):
    t = detections(beats, duration)
    down = detections(downbeats, duration)
    bounds = [bridge_bounds(t, down, pair) for pair in bridges]
    anchors, mapping, warnings = [], [], []
    combined = {key: [] for key in ("accepted", "excluded", "aligned_downbeats")}
    first = 0
    for last, right, count in [*bounds, (len(t) - 1, None, 0)]:
        if last - first < 8:
            raise ValueError("Insufficient context between repairs")
        segment = fit(
            t[first : last + 1],
            down[(down >= t[first]) & (down <= t[last])],
            duration,
            target_ms,
        )
        if not first:
            phase = segment["phase"]
        if (first and segment["phase"] != 0) or (
            right is not None and (last - first) % 4 != segment["phase"]
        ):
            raise ValueError("Downbeat phase conflict outside bridge")
        offset = len(mapping)
        if first:
            segment["anchors"][0][1] = float(t[first])
        if right is not None:
            segment["anchors"][-1][1] = float(t[last])
        anchors.extend([i + offset, s] for i, s in segment["anchors"])
        mapping.extend(range(first, last + 1))
        for key, values in combined.items():
            values.extend(first + i for i in segment[key])
        warnings.extend(segment["warnings"])
        if right is not None:
            combined["excluded"].extend(range(last + 1, right))
            mapping.extend([None] * (count - 1))
            warnings.append(
                {
                    "seconds": float(t[last]),
                    "reason": f"Listen through {t[right]:.3f} s: proposed {count} intervals in place of {right - last}; interior timing inferred",
                }
            )
            first = right
    grid = reconstruct(anchors)
    observed = [i for i, raw in enumerate(mapping) if raw is not None]
    raw_indices = [mapping[i] for i in observed]
    errors = abs(grid[observed] - t[raw_indices]) * 1000

    if errors.max() > target_ms + 1e-7 and not any(
        "Residual exceeds" in w["reason"] for w in warnings
    ):
        warnings.append(
            {
                "seconds": float(t[raw_indices[int(errors.argmax())]]),
                "reason": "Residual exceeds target after reconstruction",
            }
        )
    return {
        "phase": phase,
        **combined,
        "grid_to_raw": mapping,
        "anchors": anchors,
        "bpms": [
            60 * (b - a) / (v - u) for (a, u), (b, v) in itertools.pairwise(anchors)
        ],
        "residual_ms": residuals(errors),
        "warnings": warnings,
        "status": "review",
    }
