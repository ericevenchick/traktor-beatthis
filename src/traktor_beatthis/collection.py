"""Closed-collection safety checks and atomic installation on macOS."""

import fcntl
import os
import plistlib
import re
import stat
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from .audio import publish


def default_collection():
    root = Path.home() / "Documents" / "Native Instruments"
    paths = list(root.glob("Traktor 4.*/collection.nml"))
    if len(paths) != 1:
        raise ValueError(
            f"Found {len(paths)} Traktor 4 collections; specify --collection PATH"
        )
    return paths[0]


def require_closed():
    if sys.platform != "darwin":
        raise RuntimeError("Automatic collection updates require macOS")
    ps = subprocess.run(
        ["/bin/ps", "-ax", "-o", "comm="], capture_output=True, text=True, check=False
    )
    if ps.returncode or not ps.stdout.strip():
        raise RuntimeError("Cannot confirm Traktor is closed")
    for command in ps.stdout.splitlines():
        if re.match(r"^traktor(?:\s|$)", Path(command.strip()).name, re.IGNORECASE):
            raise RuntimeError("Quit Traktor completely before preparing the track")


def mac_location(audio):
    """Use the actual filesystem's volume name, including on the boot disk."""
    # On macOS /Users can live on a different APFS device while Traktor
    # records its path relative to the startup volume.
    root = Path("/")
    if audio.is_relative_to("/Volumes"):
        root = next(parent for parent in audio.parents if parent.is_mount())
        if root == Path("/"):
            raise ValueError("Cannot identify mounted audio volume")
    result = subprocess.run(
        ["/usr/sbin/diskutil", "info", "-plist", str(root)],
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise ValueError("Cannot determine audio volume with diskutil")
    try:
        volume = plistlib.loads(result.stdout)["VolumeName"]
    except (plistlib.InvalidFileException, KeyError) as exc:
        raise ValueError("Missing disk volume name") from exc
    return volume, "/" + str(audio.relative_to(root))


def snapshot(path):
    if (
        path.is_symlink()
        or not stat.S_ISREG(path.stat().st_mode)
        or path.stat().st_nlink != 1
    ):
        raise ValueError("Collection must be a regular file without aliases")
    return path.read_bytes()


def sync_directory(folder):
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def install(path, original, candidate, check_audio):
    """Private transaction for a validated candidate. Never overwrite a backup."""
    require_closed()
    with path.open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if snapshot(path) != original:
            raise RuntimeError("Collection changed during analysis; retry")
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        backup = path.with_name(f"{path.name}.{timestamp}.bak")
        with publish(backup) as tmp:
            tmp.write_bytes(original)
        sync_directory(path.parent)
        if backup.read_bytes() != original:
            raise RuntimeError("Backup verification failed; collection unchanged")
        print(f"Verified backup: {backup}", flush=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            staging = Path(f.name)
        try:
            staging.write_bytes(candidate)
            staging.chmod(stat.S_IMODE(os.fstat(handle.fileno()).st_mode) & 0o777)
            with staging.open("rb") as f:
                os.fsync(f.fileno())
                if f.read() != candidate:
                    raise RuntimeError("Staged collection verification failed")
            check_audio()
            require_closed()
            if (
                not os.path.samefile(handle.fileno(), path)
                or snapshot(path) != original
            ):
                raise RuntimeError("Collection changed before replacement; retry")
            os.replace(staging, path)
            sync_directory(path.parent)
        finally:
            staging.unlink(missing_ok=True)
    return backup
