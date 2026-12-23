import argparse
import glob
import json
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import soundfile as sf

from . import adapter, collection
from .audio import describe, fixture, publish, render, save, unused
from .grid import bridge_fit, detections, find_bridges, fit, fit_bridges, reconstruct
from .nml import read_grids

MODEL = {"checkpoint_path": "final0", "device": "cpu", "dbn": False}

# Add a build/layout verifier only after a clean-profile round trip.
VERIFIERS = ()


def load_model():
    from beat_this.inference import Audio2Beats

    if Path("final0").exists():
        raise ValueError("Move local 'final0' out of the way; it shadows the model ID")
    try:
        return Audio2Beats(**MODEL)
    except ValueError as exc:
        raise ValueError(
            "Cannot load final0; check cloud.cp.jku.at access or Torch cache"
        ) from exc


def detect(path, model=None):
    if model is None:
        model = load_model()
    # Audio2Beats handles channel averaging and resampling at the native rate.
    signal, sample_rate = sf.read(path, dtype="float64")
    beats, downbeats = model(signal, sample_rate)
    return list(map(float, beats)), list(map(float, downbeats))


def make_plan(
    source, beats, downbeats, target_ms, model, *, auto=True, legacy_bridge=None
):
    options = {"target_ms": target_ms, "min_segment": 4, "meter": "4/4"}
    schema = 1
    if legacy_bridge is None:
        result = fit(beats, downbeats, source["duration"], target_ms)
        if auto and result["status"] == "review":
            duration = source["duration"]
            bridges = find_bridges(
                detections(beats, duration), detections(downbeats, duration)
            )
            if bridges:
                try:
                    result = fit_bridges(beats, downbeats, duration, target_ms, bridges)
                except ValueError:
                    # Global phase can disagree even with stable local context.
                    # Keep the original review map and its timing warnings.
                    pass
                else:
                    options["automatic_bridges"] = bridges
                    schema = 3
    else:
        # Reproduce schema 2 for validation of previously saved previews only.
        result = bridge_fit(
            beats, downbeats, source["duration"], target_ms, legacy_bridge
        )
        options["bridge"] = legacy_bridge
        schema = 2
    packages = {
        name: version(name)
        for name in (
            "traktor-beatthis",
            "beat-this",
            "torch",
            "torchaudio",
            "soundfile",
            "numpy",
        )
    }
    return dict(
        schema=schema,
        source=source,
        model=model,
        packages=packages,
        options=options,
        beats=beats,
        downbeats=downbeats,
        **result,
    )


def read(path):
    data = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(data, dict):
        raise TypeError("Expected a JSON object")
    return data


def check_source(data):
    source = data["source"]
    if describe(Path(source["path"])) != source:
        raise ValueError("Stale audio or changed source metadata; analyze again")


def validate_evidence(data):
    if type(data.get("schema")) is not int or data["schema"] not in (1, 2, 3):
        raise ValueError("Unsupported plan schema; expected 1, 2 or 3")
    if data["schema"] == 2 and not isinstance(data["options"]["bridge"], list):
        raise ValueError("Missing bridge endpoints")
    check_source(data)
    if data["model"] not in (MODEL, "fixture") or not isinstance(
        data["packages"], dict
    ):
        raise ValueError("Invalid model provenance")
    if not all(
        isinstance(data["packages"].get(k), str)
        for k in (
            "beat-this",
            "torch",
            "torchaudio",
            "numpy",
            "soundfile",
            "traktor-beatthis",
        )
    ):
        raise ValueError("Missing package versions")


def load(path):
    data = read(path)
    validate_evidence(data)
    # Recompute from raw evidence so edited status, BPMs, extra anchors or
    # a fabricated phase cannot make a review plan look ready.
    expected = make_plan(
        data["source"],
        data["beats"],
        data["downbeats"],
        data["options"]["target_ms"],
        data["model"],
        legacy_bridge=data["options"]["bridge"] if data["schema"] == 2 else None,
        auto=data["schema"] == 3,
    )
    expected["packages"] = data["packages"]
    if json.dumps(data, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("Invalid or inconsistent map; refit from raw detections")
    return data


def summary(plan):
    print(f"{plan['status']} · {len(plan['bpms'])} tempo markers · {plan['model']}")
    for start, end in plan["options"].get("automatic_bridges", []):
        print(
            f"Automatic timing correction: {start:.3f}–{end:.3f} s (listen to verify)"
        )
    for (index, start), bpm in zip(plan["anchors"], plan["bpms"]):
        bar, beat = divmod(index - plan["phase"], 4)
        print(f"{start:10.6f} s  bar {bar + 1}.{beat + 1}  {bpm:.4f} BPM")
    if plan["residual_ms"]:
        print(
            "Absolute error outside bridge (ms):"
            if plan["schema"] in (2, 3)
            else "Absolute error vs detections (ms):",
            "  ".join(f"{k} {v:.3f}" for k, v in plan["residual_ms"].items()),
        )
    else:
        print("No supported grid; residuals unavailable")
    for warning in plan["warnings"]:
        print(f"{warning['seconds']:.3f} s: {warning['reason']}")


def select_files(path):
    path = path.expanduser()
    if path.is_dir():
        paths = path.iterdir()
    elif path.is_file():
        paths = [path]
    else:
        if "**" in str(path):
            raise adapter.Skip(
                "Recursive patterns are disabled; select one folder or a nonrecursive pattern"
            )
        paths = map(Path, glob.iglob(str(path)))
    selected = {}
    for item in sorted(paths):
        if item.suffix.lower() != ".flac" or item.is_symlink() or not item.is_file():
            continue
        info = item.stat()
        selected.setdefault((info.st_dev, info.st_ino), item.resolve(strict=True))
    return list(selected.values())


def select_one(path):
    matches = select_files(path)
    if len(matches) != 1:
        raise adapter.Skip(
            f"Select exactly one FLAC; matched {len(matches)}. Narrow the path or use --bulk for analysis."
        )
    return matches[0]


def run_folder():
    folder = Path.home() / ".traktor-beatthis"
    folder.mkdir(mode=0o700, exist_ok=True)
    return Path(tempfile.mkdtemp(dir=folder, prefix="run-"))


def bulk(args):
    selected = select_files(args.input)
    if not selected:
        raise adapter.Skip("No FLAC files matched")
    print(f"Selected {len(selected)} FLACs for analysis only:")
    for audio in selected:
        print(f"  {audio}")
    if args.list:
        return 0
    if args.out:
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    folder = args.out or run_folder()
    print(f"Results: {folder}", flush=True)
    model = load_model()
    results = []
    for number, audio in enumerate(selected, 1):
        row = {"path": str(audio)}
        try:
            source = describe(audio)
            beats, downbeats = detect(source["path"], model)
            plan = make_plan(source, beats, downbeats, args.target_ms, MODEL)
            check_source(plan)
            name = f"{number:04d}.json"
            save(folder / name, plan)
            status = plan["status"]
            if status == "ready" and len(plan["bpms"]) == 1:
                status = "steady"
            row.update(status=status, plan=name, markers=len(plan["bpms"]))
        except (OSError, ValueError, RuntimeError) as exc:
            row.update(status="error", reason=str(exc))
        print(
            f"{number}/{len(selected)} {audio.name}: {row['status']} {row.get('reason', '')}",
            flush=True,
        )
        results.append(row)
    save(folder / "results.json", results)
    statuses = {r["status"] for r in results}
    if "error" in statuses:
        return 1
    return 2 if "review" in statuses else 0


def prepare(args):
    audio = select_one(args.input)
    print(f"Selected only: {audio}")
    collection.require_closed()
    path = args.collection or collection.default_collection()
    original = collection.snapshot(path)
    tracks = adapter.entries(original)
    index = adapter.match(tracks, collection.mac_location(audio))
    old = adapter.replaceable(tracks[index], args.replace_grid)
    source = describe(audio)
    beats, downbeats = detect(source["path"])
    plan = make_plan(source, beats, downbeats, args.target_ms, MODEL)
    check_source(plan)
    output = run_folder() / "plan.json"
    save(output, plan)
    print(f"Plan: {output}")
    summary(plan)
    if plan["status"] != "ready":
        raise adapter.Skip("Review required; collection unchanged")
    if len(plan["bpms"]) == 1:
        raise adapter.Skip("Steady tempo fits; preserving the existing grid")
    sections = [(start, bpm) for (_, start), bpm in zip(plan["anchors"], plan["bpms"])]
    proposed = adapter.candidate(original, index, sections, args.replace_grid)
    if proposed == original:
        raise adapter.Skip("Grid already matches; no changes needed")
    print(f"Entry {index + 1}: {len(old)} → {len(sections)} proposed markers")
    if not any(verify(original, plan, proposed) for verify in VERIFIERS):
        raise ValueError(
            "Unverified Traktor reload; plan saved, collection unchanged. See docs/traktor-format.md"
        )
    collection.install(path, original, proposed, lambda: check_source(plan))
    return 0


def test_install(args):
    """Interactive single-track reload experiment; never used by bulk or export."""
    collection.require_closed()
    path = (args.collection or collection.default_collection()).absolute()
    if path.name.lower() != "collection.nml":
        raise ValueError("Select the closed Traktor profile's collection.nml")
    original = collection.snapshot(path)
    tracks = adapter.entries(original)
    plan = load(args.input)
    audio = Path(plan["source"]["path"])
    index = adapter.match(tracks, collection.mac_location(audio))
    old = adapter.replaceable(tracks[index], args.replace_grid)
    print(f"Collection: {path} ({len(tracks)} tracks)\nSelected: {audio}")
    summary(plan)
    if len(plan["bpms"]) < 2 or plan["phase"] != 0:
        raise adapter.Skip("Test requires a variable grid starting on a downbeat")
    allowed = ("Isolated timing outlier", "Residual exceeds target", "Listen through ")
    if any(not w["reason"].startswith(allowed) for w in plan["warnings"]):
        raise adapter.Skip("Unresolved beat count or phase; cannot install this plan")
    if plan["residual_ms"]["max"] > 40:
        raise adapter.Skip("Timing error exceeds 40 ms outside inferred passages")
    sections = [(s, bpm) for (_, s), bpm in zip(plan["anchors"], plan["bpms"])]
    proposed = adapter.candidate(original, index, sections, args.replace_grid)
    if proposed == original:
        raise adapter.Skip("Grid already matches; no changes needed")
    print(
        f"Entry {index + 1}: {len(old)} → {len(sections)} markers. "
        "Experimental: Traktor reload and bar phase unverified.\n"
        "This will back up and replace the entire collection.nml. Keep Traktor closed."
    )
    if not sys.stdin.isatty():
        raise adapter.Skip("Interactive confirmation required")
    try:
        answer = input(
            "After listening and checking the paths, type INSTALL to approve this grid: "
        )
    except EOFError:
        answer = ""
    if answer != "INSTALL":
        raise adapter.Skip("Cancelled; collection unchanged")
    collection.install(path, original, proposed, lambda: check_source(plan))
    print(
        "Installed. Reopen Traktor without reanalysis and verify after a second launch."
    )
    return 0


def run(args):
    if args.command == "test-install":
        return test_install(args)
    if args.command == "bulk":
        return bulk(args)
    if args.command == "prepare":
        return prepare(args)
    if args.command == "proof":
        unused(args.out)
        original = collection.snapshot(args.collection)
        result = adapter.proof(original)
        with publish(args.out) as tmp:
            tmp.write_bytes(result)
            if collection.snapshot(args.collection) != original:
                raise ValueError("Baseline changed during preparation")
        print(
            f"Isolated click test only: 1 → 3 markers (120/128/120 BPM). Candidate: {args.out}"
        )
        return 0
    if args.command == "inspect":
        for number, markers in read_grids(args.input):
            print(f"Entry {number}: {len(markers)} grid markers")
            for start, bpm in markers:
                print(f"  {start:.9f} s  {bpm:.6f} BPM")
        return 0
    if hasattr(args, "out"):
        unused(args.out)
    if args.command == "fixture":
        fixture(args.out)
        print(f"Created {args.out}/click.flac and truth.json")
        return 0
    if args.command in ("analyze", "refit", "preview"):
        if args.click_db is not None:
            if not args.click_out:
                raise ValueError("--click-db requires --click-out")
            if not -60 <= args.click_db <= 24:
                raise ValueError("--click-db must be between -60 and +24 dB")
        if args.click_out:
            unused(args.click_out)
            if args.click_out.suffix.lower() not in (".wav", ".flac"):
                raise ValueError("Choose a .flac or .wav click preview")
            if (
                args.command != "preview"
                and args.click_out.resolve() == args.out.resolve()
            ):
                raise ValueError("Choose separate plan and preview outputs")
    if args.command == "analyze":
        source = describe(args.input)
        beats, downbeats = detect(source["path"])
        plan = make_plan(source, beats, downbeats, args.target_ms, MODEL)
        check_source(plan)
        save(args.out, plan)
    elif args.command == "refit":
        raw = read(args.input)
        if "schema" in raw:
            validate_evidence(raw)
        else:
            if set(raw) != {"source", "samples", "sections", "beats", "downbeats"}:
                raise ValueError("Expected fixture truth or a plan")
            check_source(raw)
        plan = make_plan(
            raw["source"],
            raw["beats"],
            raw["downbeats"],
            args.target_ms,
            raw.get("model", "fixture"),
            auto=not args.no_auto,
        )
        if "schema" in raw:
            plan["packages"] = raw["packages"]
        save(args.out, plan)
    else:
        plan = load(args.input)
        if args.command == "export":
            if plan["status"] != "ready":
                summary(plan)
                print("Skipped: review required")
                return 2
            if not args.collection.is_file():
                raise ValueError(f"Missing baseline: {args.collection}")
            raise ValueError(
                "Traktor integration unavailable: no verified flexible-grid layout. "
                "No collection read or written. See docs/traktor-format.md"
            )
    if args.click_out:
        render(plan, reconstruct(plan["anchors"]), args.click_out, args.click_db or 0.0)
    summary(plan)
    return 0 if plan["status"] == "ready" else 2


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--bulk":
        argv[0] = "bulk"
    elif argv and argv[0].lower().endswith(".flac"):
        argv.insert(0, "prepare")
    parser = argparse.ArgumentParser(prog="traktor-beatthis")
    commands = parser.add_subparsers(dest="command", required=True)
    batch = commands.add_parser(
        "bulk",
        help="Analyze only the selected folder or quoted pattern; no collection writes",
    )
    batch.add_argument("input", type=Path)
    batch.add_argument(
        "--list", action="store_true", help="List selected paths without analysis"
    )
    batch.add_argument("--target-ms", type=float, default=20.0)
    batch.add_argument("--out", type=Path, help="New results directory")
    prepare_parser = commands.add_parser(
        "prepare", help="Mac: analyze and check a proposed update (installation gated)"
    )
    prepare_parser.add_argument("input", type=Path)
    prepare_parser.add_argument("--collection", type=Path)
    prepare_parser.add_argument("--target-ms", type=float, default=20.0)
    prepare_parser.add_argument("--replace-grid", action="store_true")
    trial = commands.add_parser(
        "test-install",
        help="Experimental: back up and replace a closed collection after interactive review",
    )
    trial.add_argument("input", type=Path, help="Saved plan JSON")
    trial.add_argument("--collection", type=Path)
    trial.add_argument("--replace-grid", action="store_true", required=True)
    proof = commands.add_parser(
        "proof", help="Create a test candidate only for an isolated click.flac baseline"
    )
    proof.add_argument("--collection", type=Path, required=True)
    proof.add_argument("--out", type=Path, required=True)
    inspect = commands.add_parser("inspect", help="Read NML v20 grid markers")
    inspect.add_argument("input", type=Path)
    for name in ("fixture", "analyze", "refit", "preview", "export"):
        p = commands.add_parser(name)
        if name != "fixture":
            p.add_argument("input", type=Path)
        if name != "preview":
            p.add_argument("--out", type=Path, required=True)
        if name in ("analyze", "refit"):
            p.add_argument("--target-ms", type=float, default=20.0)
        if name in ("analyze", "refit", "preview"):
            p.add_argument(
                "--click-out",
                type=Path,
                help="Render the proposed grid over the original audio as FLAC or WAV",
            )
            p.add_argument(
                "--click-db",
                type=float,
                help="Click gain relative to music in dB (default 0; try +3)",
            )
        if name == "refit":
            p.add_argument(
                "--no-auto",
                action="store_true",
                help="Refit without automatic timing corrections",
            )
        if name == "export":
            p.add_argument("--collection", type=Path, required=True)
            p.add_argument(
                "--replace-grid",
                action="store_true",
                help="Reserved; export unverified",
            )
    try:
        return run(parser.parse_args(argv))
    except SystemExit as exc:
        return int(bool(exc.code))
    except adapter.Skip as exc:
        print(f"Skipped: {exc}", file=sys.stderr)
        return 2
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        RuntimeError,
        ImportError,
        OverflowError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
