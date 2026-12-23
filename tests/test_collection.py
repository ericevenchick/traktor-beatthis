from pathlib import Path

import pytest

from traktor_beatthis import adapter, cli, collection
from traktor_beatthis.audio import fixture
from traktor_beatthis.nml import read_grids

BASE = b"""<NML VERSION="20"><HEAD PROGRAM="Traktor Pro 4"/>
<COLLECTION ENTRIES="1"><ENTRY>
<LOCATION DIR="/:Music/:Various Artists/:" FILE="click.flac" VOLUME="Mac"/>
<TEMPO BPM="120.000000" BPM_QUALITY="100.000000"/>
<INFO FLAGS="12" RATING="5"/><!-- keep --><UNKNOWN DATA="unchanged"/>
<CUE_V2 NAME="Verse" TYPE="0" START="5000" HOTCUE="1"/>
<CUE_V2 NAME="AutoGrid" DISPL_ORDER="0" TYPE="4" START="1000.000000" LEN="0.000000" REPEATS="-1" HOTCUE="-1"><GRID BPM="120.000000"/>
</CUE_V2>
<CUE_V2 NAME="Loop" TYPE="5" START="9000" LEN="4000" HOTCUE="4"/>
</ENTRY></COLLECTION><PLAYLISTS><UNKNOWN/></PLAYLISTS></NML>"""


def test_proof(tmp_path):
    baseline = tmp_path / "baseline.nml"
    output = tmp_path / "candidate.nml"
    baseline.write_bytes(BASE)
    args = ["proof", "--collection", str(baseline), "--out", str(output)]
    assert cli.main(args) == 0
    assert list(read_grids(output)) == [(1, [(1, 120), (17, 128), (32, 120)])]
    result = output.read_bytes()
    assert baseline.read_bytes() == BASE
    for line in BASE.splitlines():
        if b"AutoGrid" not in line:
            assert line in result
    assert cli.main(args) == 1
    again = adapter.candidate(result, 0, [(1, 120), (17, 128), (32, 120)], True)
    assert again == result
    with pytest.raises(adapter.Skip, match="multi-tempo"):
        adapter.candidate(result, 0, [(1, 120)], False)
    with pytest.raises(ValueError):
        adapter.proof(BASE.replace(b"click.flac", b"real.flac"))


@pytest.mark.parametrize(
    "a,b",
    [
        (b"<ENTRY>", b'<ENTRY LOCK="1">'),
        (b'HOTCUE="-1"', b'HOTCUE="2"'),
        (b"<GRID BPM=", b'<GRID EXTRA="1" BPM='),
        (b"AutoGrid", b"Important"),
    ],
)
def test_preserve_cues(a, b):
    with pytest.raises(adapter.Skip):
        adapter.proof(BASE.replace(a, b))


@pytest.mark.parametrize("state", [b"", b' LOCK="0"'])
def test_lock_timestamp_is_preserved_on_unlocked_entry(state):
    timestamp = b' LOCK_MODIFICATION_TIME="2026-01-02T03:04:05"'
    entry = b"<ENTRY" + state + timestamp + b"><MODIFICATION_INFO" + timestamp + b"/>"
    assert entry in adapter.proof(BASE.replace(b"<ENTRY>", entry))


def test_lock_state_takes_precedence_over_timestamp():
    entry = b'<ENTRY LOCK_MODIFICATION_TIME="2026-01-02T03:04:05" LOCK="1">'
    with pytest.raises(adapter.Skip, match='ENTRY LOCK="1".*Unlock'):
        adapter.proof(BASE.replace(b"<ENTRY>", entry))


def test_unrecognized_lock_identifies_field():
    with pytest.raises(adapter.Skip, match="INFO GRID_LOCK='yes'"):
        adapter.proof(BASE.replace(b"<INFO ", b'<INFO GRID_LOCK="yes" '))


def edge_plan(beats, down):
    return cli.make_plan({"duration": 40}, beats, down, 20.0, cli.MODEL)


def test_clean_pickup_keeps_original_time():
    beats = [i * 0.5 for i in range(31)] + [15.5 + i * 0.48 for i in range(33)]
    plan = edge_plan(beats, beats[3::4])
    sections = adapter.install_sections(plan)
    assert sections[0] == pytest.approx((1.5, 120))
    assert sections[1] == pytest.approx((15.5, 125))
    assert plan["anchors"][0] == [0, 0]


def test_conflicting_edge_detections_and_late_outlier():
    beats = [i * 0.5 for i in range(31)] + [15.5 + i * 0.54 for i in range(33)]
    down = [beats[i] for i in [0, 3, 4, *range(7, 60, 4), 62]]
    beats[61] += 0.1
    plan = edge_plan(beats, down)
    assert plan["residual_ms"]["max"] > 40
    sections = adapter.install_sections(plan)
    assert sections[0][0] == 3.5
    assert all(time < beats[59] for time, _ in sections)


def test_interior_error_still_blocks_install():
    beats = [i * 0.5 for i in range(32)] + [16 + i * 0.48 for i in range(32)]
    down = beats[3::4]
    with pytest.raises(adapter.Skip, match="phase"):
        adapter.install_sections(edge_plan(beats, down[:5] + down[6:]))
    beats[25] += 0.1
    with pytest.raises(adapter.Skip, match="40 ms"):
        adapter.install_sections(edge_plan(beats, down))


def test_transaction(tmp_path, monkeypatch):
    path = tmp_path / "collection.nml"
    path.write_bytes(BASE)
    monkeypatch.setattr(collection, "require_closed", lambda: None)
    proposed = adapter.proof(BASE)
    backup = collection.install(path, BASE, proposed, lambda: None)
    assert backup.read_bytes() == BASE and path.read_bytes() == proposed
    with pytest.raises(RuntimeError, match="changed"):
        collection.install(path, BASE, proposed, lambda: None)


@pytest.mark.parametrize("failure", ["audio", "open", "race", "replace", "backup"])
def test_interrupted(tmp_path, monkeypatch, failure):
    path = tmp_path / "collection.nml"
    path.write_bytes(BASE)
    closed = iter([True, failure != "open"])

    def check_closed():
        if not next(closed):
            raise RuntimeError("Traktor reopened")

    def check_audio():
        if failure == "audio":
            raise RuntimeError("Stale")
        if failure == "race":
            path.write_bytes(b"someone else")

    def fail(*args):
        raise OSError("disk error")

    monkeypatch.setattr(collection, "require_closed", check_closed)
    if failure == "replace":
        monkeypatch.setattr(collection.os, "replace", fail)
    if failure == "backup":
        monkeypatch.setattr(collection.os, "link", fail)
    with pytest.raises((OSError, RuntimeError)):
        collection.install(path, BASE, adapter.proof(BASE), check_audio)
    assert path.read_bytes() == (b"someone else" if failure == "race" else BASE)
    assert all(b.read_bytes() == BASE for b in tmp_path.glob("*.bak"))


def test_selection(tmp_path):
    pattern = tmp_path / "*Song*.flac"
    with pytest.raises(adapter.Skip):
        cli.select_one(pattern)
    track = tmp_path / "My Song [edit].flac"
    track.touch()
    assert cli.select_one(pattern) == track
    (tmp_path / "Other Song.flac").touch()
    assert cli.select_one(track) == track
    assert cli.main([str(pattern)]) == 2


def test_one_command(tmp_path, monkeypatch, capsys):
    data = fixture(tmp_path)
    path = tmp_path / "collection.nml"
    path.write_bytes(BASE)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(collection, "default_collection", lambda: path)
    monkeypatch.setattr(collection, "require_closed", lambda: None)
    monkeypatch.setattr(
        collection,
        "mac_location",
        lambda _: ("Mac", "/Music/Various Artists/click.flac"),
    )
    args = [str(tmp_path / "click.flac")]
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("Unexpected prompt"))
    monkeypatch.setattr(cli, "detect", lambda _: (data["beats"], data["downbeats"]))
    assert cli.main(args) == 0
    assert "Analysis only" in capsys.readouterr().out
    assert cli.main([*args, "--replace"]) == 1
    assert path.read_bytes() == BASE and not list(tmp_path.glob("*.bak"))
    args.append("--replace-grid")
    monkeypatch.setattr(
        cli, "detect", lambda _: (data["beats"][:16], data["downbeats"][:4])
    )
    assert cli.main(args) == 2
    assert "Steady tempo" in capsys.readouterr().err
    monkeypatch.setattr(cli, "detect", lambda _: (data["beats"], data["downbeats"]))
    assert path.read_bytes() == BASE and not list(tmp_path.glob("*.bak"))
    assert cli.main(args) == 0
    assert path.read_bytes() == adapter.proof(BASE)
    assert next(tmp_path.glob("*.bak")).read_bytes() == BASE
    assert not (tmp_path / ".traktor-beatthis").exists()
    assert cli.main(args) == 2
    assert len(list(tmp_path.glob("*.bak"))) == 1


def test_single_track_timing_checks(tmp_path, monkeypatch):
    data = fixture(tmp_path)
    path = tmp_path / "collection.nml"
    path.write_bytes(BASE)
    monkeypatch.setattr(collection, "default_collection", lambda: path)
    monkeypatch.setattr(collection, "require_closed", lambda: None)
    monkeypatch.setattr(
        collection,
        "mac_location",
        lambda _: ("Mac", "/Music/Various Artists/click.flac"),
    )
    args = [str(tmp_path / "click.flac"), "--replace-grid"]
    bad = data["beats"].copy()
    bad.pop(20)
    monkeypatch.setattr(cli, "detect", lambda _: (bad, data["downbeats"]))
    assert cli.main(args) == 2
    assert path.read_bytes() == BASE and not list(tmp_path.glob("*.bak"))
    # Spurious subdivisions inside a stable section are automatically repaired.
    beats = data["beats"].copy()
    beats[9:16] = [5.25, 5.5, 5.75, 6.25, 6.75, 7.25, 7.75, 8.25, 8.5, 8.75]
    down = data["downbeats"].copy()
    down[3] = 7.25
    monkeypatch.setattr(cli, "detect", lambda _: (beats, down))
    assert cli.main(args) == 0
    assert (1, [(1, 120), (5, 120), (9, 120), (17, 128), (32, 120)]) == next(
        read_grids(path)
    )
    assert next(tmp_path.glob("*.bak")).read_bytes() == BASE
    assert cli.main(args) == 2
    assert len(list(tmp_path.glob("*.bak"))) == 1
