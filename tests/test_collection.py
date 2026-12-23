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
    monkeypatch.setattr(cli, "detect", lambda _: pytest.fail("unselected analysis"))
    assert cli.main(args) == 2
    args.append("--replace-grid")
    monkeypatch.setattr(
        cli, "detect", lambda _: (data["beats"][:16], data["downbeats"][:4])
    )
    assert cli.main(args) == 2
    assert "Steady tempo" in capsys.readouterr().err
    monkeypatch.setattr(cli, "detect", lambda _: (data["beats"], data["downbeats"]))
    assert cli.main(args) == 1
    assert "Unverified" in capsys.readouterr().err
    assert path.read_bytes() == BASE and not list(tmp_path.glob("*.bak"))
    # Exercise the future verified path only on a throwaway file.
    monkeypatch.setattr(cli, "VERIFIERS", (lambda *_: True,))
    assert cli.main(args) == 0
    assert path.read_bytes() == adapter.proof(BASE)
    assert next(tmp_path.glob("*.bak")).read_bytes() == BASE


def test_interactive_install(tmp_path, monkeypatch):
    data = fixture(tmp_path)
    path = tmp_path / "collection.nml"
    path.write_bytes(BASE)
    plan = tmp_path / "fresh.json"
    monkeypatch.setattr(collection, "default_collection", lambda: path)
    monkeypatch.setattr(collection, "require_closed", lambda: None)
    monkeypatch.setattr(
        collection,
        "mac_location",
        lambda _: ("Mac", "/Music/Various Artists/click.flac"),
    )
    args = ["test-install", str(plan), "--replace-grid"]
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "INSTALL")
    bad = data["beats"].copy()
    bad.pop(20)
    cli.save(
        plan, cli.make_plan(data["source"], bad, data["downbeats"], 20.0, cli.MODEL)
    )
    assert cli.main(args) == 2
    plan.unlink()
    cli.save(
        plan,
        cli.make_plan(
            data["source"],
            data["beats"],
            data["downbeats"],
            20.0,
            cli.MODEL,
            legacy_bridge=[5.0, 13.0],
        ),
    )
    monkeypatch.setattr("builtins.input", lambda _: "no")
    assert cli.main(args) == 2
    assert path.read_bytes() == BASE and not list(tmp_path.glob("*.bak"))
    monkeypatch.setattr("builtins.input", lambda _: "INSTALL")
    assert cli.main(args) == 0
    assert next(tmp_path.glob("*.bak")).read_bytes() == BASE
    assert cli.main(args) == 2
    assert len(list(tmp_path.glob("*.bak"))) == 1
