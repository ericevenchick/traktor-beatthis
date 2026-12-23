"""Read-only inspection of the observed Traktor Pro 4 marker layout."""

from math import isfinite
from xml.etree import ElementTree as ET


def read_grids(path):
    """Yield collection entry number (one-based) and (seconds, BPM) pairs."""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Invalid NML: {exc}") from exc
    collection = root.find("COLLECTION")
    if root.tag != "NML" or root.get("VERSION") != "20" or collection is None:
        raise ValueError("Expected an NML version 20 collection")

    for number, entry in enumerate(collection.findall("ENTRY"), 1):
        markers = []
        for cue in entry.findall("CUE_V2"):
            grids = cue.findall("GRID")
            if cue.get("TYPE") != "4" and not grids:
                continue
            if cue.get("TYPE") != "4" or len(grids) != 1:
                raise ValueError(f"Entry {number}: unsupported grid cue layout")
            start = float(cue.get("START", "nan")) / 1000
            bpm = float(grids[0].get("BPM", "nan"))
            if not (isfinite(start) and start >= 0 and isfinite(bpm) and bpm > 0):
                raise ValueError(f"Entry {number}: invalid marker position or BPM")
            markers.append((start, bpm))
        markers.sort()
        if len({start for start, _ in markers}) != len(markers):
            raise ValueError(f"Entry {number}: coincident grid markers")
        yield number, markers
