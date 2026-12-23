"""Identity checks for already-decoded locations. No NML interpretation."""

from pathlib import PurePosixPath
from unicodedata import normalize


def identity(volume, path):
    location = PurePosixPath(path)
    if (
        not volume
        or not location.is_absolute()
        or ".." in location.parts
        or not location.name
    ):
        raise ValueError("Need a volume and absolute decoded file path")
    return normalize("NFC", volume), normalize("NFC", str(location))


def unique_match(source, locations):
    key = identity(*source)
    indices = [i for i, loc in enumerate(locations) if identity(*loc) == key]
    if len(indices) != 1:
        raise ValueError(f"Expected one full location match; found {len(indices)}")
    return indices[0]
