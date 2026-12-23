"""Experimental NML v20 serialization for controlled reload tests."""

import re
from copy import deepcopy
from itertools import pairwise
from xml.etree import ElementTree as ET
from xml.parsers import expat

from .grid import phase_conflicts, reconstruct
from .location import unique_match


class Skip(ValueError):
    """Preserve the user's existing grid and explain why."""


def half_bar_only(plan, mapping, down):
    """Require continuous observed beats and two sustained 4/4 interpretations."""
    if None in mapping or not down:
        return False
    if down[0] >= 4 or len(mapping) - down[-1] > 4:
        return False
    if any((i - plan["phase"]) % 2 for i in down):
        return False
    # A two-beat shift shortens or lengthens a four-beat label interval
    # by two. A missing full bar or an odd offset still blocks installation.
    if any(b - a not in (2, 4, 6) for a, b in pairwise(down)):
        return False
    times = plan["beats"]
    intervals = [times[b] - times[a] for a, b in pairwise(mapping)]
    return all(max(a, b) <= 1.25 * min(a, b) for a, b in pairwise(intervals))


def install_sections(plan):
    """Keep the fitted beat timeline even if bar labels differ by half a bar."""
    if not plan["bpms"]:
        raise Skip("No supported grid")
    grid = reconstruct(plan["anchors"])
    mapping = plan.get("grid_to_raw", range(len(grid)))
    aligned = set(plan["aligned_downbeats"])
    down = [i for i, raw in enumerate(mapping) if raw in aligned]
    conflicts = phase_conflicts(plan)
    if conflicts and not half_bar_only(plan, mapping, down):
        raise Skip("Bar phase unresolved; insufficient evidence of a continuous pulse")
    last = len(grid) - 1
    start, end = plan["phase"], last
    allowed = (
        "Isolated timing outlier",
        "Residual exceeds target",
        "Listen through ",
        "Duplicate peak excluded",
    )
    meter = ("Inconsistent 4/4", "Missing downbeat evidence at track edge")
    for warning in plan["warnings"]:
        reason = warning["reason"]
        if reason.startswith(allowed):
            continue
        if conflicts and reason.startswith("Inconsistent 4/4"):
            continue
        if not reason.startswith(meter):
            raise Skip(f"Unresolved timing at {warning['seconds']:.3f} s: {reason}")
        # A conflict at the first good downbeat can refer to its predecessor.
        # Require two complete, consecutive measures on the retained side.
        time = warning["seconds"]
        if time <= grid[min(8, last)] + 0.04:
            start = max(
                start,
                next((i for i in down if plan["beats"][mapping[i]] >= time), last),
            )
        elif time >= grid[max(0, last - 8)] - 0.04:
            end = min(
                end,
                next(
                    (i for i in reversed(down) if plan["beats"][mapping[i]] < time), 0
                ),
            )
        else:
            raise Skip(f"Unresolved downbeat phase at {time:.3f} s")

    for i, raw in enumerate(mapping):
        if raw is None or abs(grid[i] - plan["beats"][raw]) <= 0.040000001:
            continue
        if conflicts:
            raise Skip(
                f"Half-bar disagreement with timing error over 40 ms at {plan['beats'][raw]:.3f} s"
            )
        if i < 8:
            start = max(start, i + 1)
        elif i > last - 8:
            end = min(end, i - 1)
        else:
            raise Skip(f"Timing error exceeds 40 ms at {plan['beats'][raw]:.3f} s")

    def supported(i, step):
        return (i - plan["phase"]) % 4 == 0 and all(
            i + k * step in down for k in range(3)
        )

    if start or end != last:
        if start and not conflicts:
            start = next((i for i in down if start <= i <= 8 and supported(i, 4)), last)
        if end != last:
            end = next(
                (
                    i
                    for i in reversed(down)
                    if last - 8 <= i <= end and supported(i, -4)
                ),
                0,
            )
        if end - start < 16:
            raise Skip("Insufficient stable bars to resolve track edges")
        print(
            f"Supported grid: {grid[start]:.3f}–{grid[end]:.3f} s. "
            "Check timing outside this range in Traktor."
        )

    sections = []
    for ((a, _), (b, _)), bpm in zip(
        pairwise(plan["anchors"]), plan["bpms"], strict=True
    ):
        if b <= start or a >= end:
            continue
        sections.append((float(grid[max(a, start)]), bpm))
    if len({round(bpm, 6) for _, bpm in sections}) < 2:
        raise Skip("Steady tempo fits; preserving the existing grid")
    if conflicts:
        print(
            "Warning: preserving the continuous beat pulse. Bar accents may be two beats off; check phrase alignment."
        )
    return sections


def entries(data):
    if b"<!DOCTYPE" in data or b"\x00" in data:
        raise ValueError("Expected UTF-8 NML without a DTD")
    try:
        root = ET.fromstring(data.decode("utf-8-sig"))
    except ET.ParseError as exc:
        raise ValueError(f"Malformed NML: {exc}") from exc
    head = root.find("HEAD")
    if (
        root.tag != "NML"
        or root.get("VERSION") != "20"
        or head is None
        or head.get("PROGRAM") != "Traktor Pro 4"
        or len(root.findall("COLLECTION")) != 1
    ):
        raise ValueError("Expected a Traktor Pro 4 NML v20 collection")
    tracks = root.findall("COLLECTION/ENTRY")
    if root.find("COLLECTION").get("ENTRIES") != str(len(tracks)):
        raise ValueError("Collection entry count mismatch")
    return tracks


def location(entry):
    (loc,) = entry.findall("LOCATION")
    directory, name = loc.get("DIR", ""), loc.get("FILE", "")
    if (
        not directory.startswith("/:")
        or not directory.endswith("/:")
        or "/" in name
        or not name
    ):
        raise ValueError("Unsupported NML location")
    return loc.get("VOLUME"), directory.replace("/:", "/") + name


def match(tracks, source):
    try:
        return unique_match(source, [location(t) for t in tracks])
    except ValueError as exc:
        raise Skip(f"Cannot uniquely match audio volume and path: {exc}") from exc


def replaceable(track, replace_grid):
    if track.get("LOCK") == "1":
        raise Skip(
            'Track is locked (ENTRY LOCK="1"). Unlock the beatgrid in Traktor, '
            "quit Traktor completely, then retry."
        )
    for node in track.iter():
        for key, value in node.attrib.items():
            if "LOCK" not in key.upper() or value == "0":
                continue
            # Traktor can retain the time of a lock change after unlocking.
            if key == "LOCK_MODIFICATION_TIME" and node.tag in {
                "ENTRY",
                "MODIFICATION_INFO",
            }:
                continue
            raise Skip(
                f"Unknown lock metadata: {node.tag} {key}={value!r}. "
                "Collection unchanged; check the track's lock state in Traktor."
            )
    cues = [
        c for c in track.findall("CUE_V2") if c.get("TYPE") == "4" or c.findall("GRID")
    ]
    if not cues:
        raise Skip("No existing marker; insertion layout unverified")
    if not replace_grid:
        kind = "multi-tempo" if len(cues) > 1 else "existing"
        raise Skip(
            f"Preserving {kind} grid; deliberate replacement requires --replace-grid"
        )
    for cue in cues:
        if cue.get("HOTCUE") != "-1":
            raise Skip("Grid marker shares a hotcue or has unknown slot")
        if cue.get("NAME") not in {"AutoGrid", "Beat Marker"}:
            raise Skip("Preserving custom grid cue name")
        if (
            set(cue.attrib)
            != {"TYPE", "NAME", "DISPL_ORDER", "HOTCUE", "START", "LEN", "REPEATS"}
            or cue.get("TYPE") != "4"
            or cue.get("DISPL_ORDER") != "0"
            or cue.get("REPEATS") != "-1"
            or float(cue.get("LEN")) != 0
            or len(cue) != 1
            or cue[0].tag != "GRID"
            or set(cue[0].attrib) != {"BPM"}
            or len(cue[0])
            or any(s.strip() for s in cue.itertext())
        ):
            raise Skip("Unknown grid metadata; cannot safely replace")
    return cues


def spans(data, index):
    """Locate only the selected direct children, preserving all other XML bytes."""
    parser = expat.ParserCreate()
    stack = []
    current = -1
    result = []

    def start(name, attrs):
        nonlocal current
        if stack == ["NML", "COLLECTION"] and name == "ENTRY":
            current += 1
        if stack == ["NML", "COLLECTION", "ENTRY"] and current == index:
            offset = parser.CurrentByteIndex
            if name == "TEMPO":
                result.append((name, offset, data.index(b">", offset) + 1))
            if name == "CUE_V2" and attrs.get("TYPE") == "4":
                end = data.index(b"</CUE_V2>", offset) + len(b"</CUE_V2>")
                raw = data[offset:end]
                if b"<!" in raw or b"<?" in raw:
                    raise Skip("Preserving embedded marker annotations")
                result.append((name, offset, end))
        stack.append(name)

    parser.StartElementHandler = start
    parser.EndElementHandler = lambda name: stack.pop()
    parser.Parse(data, True)
    return result


def candidate(data, index, sections, replace_grid):
    original = entries(data)
    track = original[index]
    cues = replaceable(track, replace_grid)
    if len(track.findall("TEMPO")) != 1 or not sections:
        raise Skip("Expected a single track tempo and a nonempty grid")
    expected = deepcopy(track)
    old = replaceable(expected, True)
    previous = -1
    markers = []
    for seconds, bpm in sections:
        start = f"{seconds * 1000:.6f}"
        tempo = f"{bpm:.6f}"
        if (
            not previous < float(start) < float("inf")
            or float(start) < 0
            or not 0 < float(tempo) < float("inf")
        ):
            raise ValueError("Invalid serialized grid")
        previous = float(start)
        marker = ET.Element(
            "CUE_V2",
            NAME="Beat Marker",
            DISPL_ORDER="0",
            TYPE="4",
            START=start,
            LEN="0.000000",
            REPEATS="-1",
            HOTCUE="-1",
        )
        ET.SubElement(marker, "GRID", BPM=tempo)
        markers.append(marker)
    first = markers[0][0].get("BPM")
    if (
        track.find("TEMPO").get("BPM") == first
        and len(cues) == len(markers)
        and all(
            a.attrib == b.attrib and a[0].attrib == b[0].attrib
            for a, b in zip(cues, markers)
        )
    ):
        return data
    expected.find("TEMPO").set("BPM", first)
    place = list(expected).index(old[0])
    for node in old:
        expected.remove(node)
    expected[place:place] = markers

    changes = spans(data, index)
    if len(changes) != len(cues) + 1:
        raise ValueError("Unexpected marker boundaries")
    pieces = []
    cursor = 0
    encoded = b"\n".join(ET.tostring(m) for m in markers)
    for kind, a, b in changes:
        pieces.append(data[cursor:a])
        if kind == "TEMPO":
            value, count = re.subn(
                rb' BPM="[^"]*"', f' BPM="{first}"'.encode(), data[a:b]
            )
            if count != 1:
                raise Skip("Unsupported TEMPO encoding")
            pieces.append(value)
        else:
            pieces.append(encoded)
            encoded = b""
        cursor = b
    output = b"".join([*pieces, data[cursor:]])
    # Independent semantic allowlist: the track BPM and the replaced grid
    # elements only. Everything outside the selected spans is copied verbatim.
    actual = entries(output)[index]
    for element in (expected, actual):
        for node in element:
            if not (node.tail or "").strip():
                node.tail = None
    if ET.tostring(actual) != ET.tostring(expected):
        raise ValueError("Unexpected semantic change in candidate")
    return output


def proof(data):
    """No user-supplied map or general export: only the disposable baseline."""
    tracks = entries(data)
    if len(tracks) != 1 or location(tracks[0])[1].split("/")[-1] != "click.flac":
        raise ValueError(
            "Use an isolated collection containing only the generated click.flac"
        )
    cues = replaceable(tracks[0], True)
    if (
        len(cues) != 1
        or not 999 <= float(cues[0].get("START")) <= 1001
        or float(cues[0][0].get("BPM")) != 120
    ):
        raise ValueError("Expected one 120 BPM marker at 1.000 s")
    return candidate(data, 0, [(1, 120), (17, 128), (32, 120)], True)
