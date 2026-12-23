# traktor-beatthis

Make a 4/4 tempo map for one FLAC, inspect the timing, and listen to
the proposed grid over the original audio. Python 3.11, uv, CPU. Target:
Apple Silicon macOS; developed on Linux.

**Traktor Pro 4 reload is unverified.** On macOS, `--replace-grid` authorizes
an experimental single-track update without a confirmation prompt.
No audio tag writes. See [capture protocol and
requested samples](docs/traktor-format.md) and [test results](docs/validation.md).

## Install with uv

With [uv](https://docs.astral.sh/uv/) and Git installed, run:

```sh
uv tool install --python 3.11 git+https://github.com/ericevenchick/traktor-beatthis.git
traktor-beatthis --help
```

If the command isn't on your PATH, run `uv tool update-shell` and open
a new terminal. The installed command works from any directory. Omit
`uv run` from the CLI examples below when using the installed tool.

To update from GitHub, run `uv tool upgrade traktor-beatthis`.
To remove it, run `uv tool uninstall traktor-beatthis`.

## Select one song on macOS

Quit Traktor completely. From the album directory run:

```sh
traktor-beatthis "*Dead Disco.flac" --replace-grid
```

Use the original FLAC already in the collection. This command analyzes
the track, verifies a timestamped backup, then atomically replaces
`collection.nml` with the selected track's grid updated. No JSON file
or prompt. Omit `--replace-grid` for analysis only, without opening the
collection. Use `analyze --out` if you want a saved plan.

Only the selected FLAC goes through inference. Zero or multiple matches
stop before analysis in single-song mode. Exact
filenames take precedence. NML matching uses the volume and full path.
With multiple Traktor versions or custom storage, add `--collection
"/path/to/collection.nml"`. Otherwise exactly one
`~/Documents/Native Instruments/Traktor 4.*/collection.nml` is required.

Tracks without a marker, lock indications, custom marker names, unknown
grid fields or shared slots are skipped. Steady fits, unresolved beat-count
problems, unresolved phase conflicts and interior errors over 40 ms outside
inferred sections also stop installation. **A review status can still be
installed.** For pickups or uncertain edges the installer can omit up to
eight beats at either end, requiring two consecutive bars at each adjusted
boundary. Analysis and preview retain the pickups. Check the printed
supported range: Traktor may extend the first or last tempo beyond it.
Check the final `Installed` or `Skipped`
message. The backup covers the whole NML file only, excluding tags and
caches. Keep other writers closed throughout.

Reopen without reanalysis; verify tempo, downbeats, cues and loops, then
quit and reopen again. To roll back, quit Traktor and restore the printed
timestamped backup as `collection.nml`. This undoes subsequent collection
edits too. Process checks and advisory locks cannot prevent another app
from writing concurrently.

## Analyze a selected folder or pattern

```sh
uv run traktor-beatthis --bulk "$HOME/Music/Live Drums" --list
uv run traktor-beatthis --bulk "$HOME/Music/Live Drums" --out live-plans
uv run traktor-beatthis --bulk "$HOME/Music/Metric/*Disco*.flac"
```

`--list` previews selection without loading the model or creating files.
Bulk mode reads only the supplied paths and never opens a Traktor
collection. A folder selects its immediate FLAC files. Quote patterns so
the CLI handles expansion. Recursive `**` is disabled; file symlinks are
ignored and hard-linked copies count once. The model loads once per run.
Each track gets a numbered plan; `results.json` maps paths to plans and
reports `steady`, `ready`, `review` or `error`. A bad track does not stop
the rest. Exit 1 if any error, otherwise 2 for any review, otherwise 0.
Use a new results directory or omit `--out` for a private run folder.
Bulk collection updates remain disabled pending single-song reload testing.

## Start with known times

In a fresh checkout, with [uv](https://docs.astral.sh/uv/) installed:

```sh
uv sync
uv run traktor-beatthis fixture --out test-song/
uv run traktor-beatthis refit test-song/truth.json --out fixture.json
uv run traktor-beatthis preview fixture.json --click-out fixture-check.wav
uv run pytest -q
```

`click.flac` is a disposable 48 kHz, 24-bit, 48-second test track.
After a second of silence, listen for 24 bars with higher, louder ones.
The three eight-bar sections start at 1, 17 and 32 seconds. `truth.json`
stores sample positions and seconds separately from the audio. This path
uses known timestamps without inference. Keep files in place: plans refer
to the original resolved path. Use a new output name on each run.

## Analyze one recording

```sh
uv run traktor-beatthis analyze "Dead Disco.flac" --out song.json
uv run traktor-beatthis preview song.json --click-out check.flac
uv run traktor-beatthis refit song.json --target-ms 15 --out tighter.json
uv run traktor-beatthis preview tighter.json
```

`--click-out` writes a new 24-bit `.flac` or `.wav` with audible clicks.
Use `--click-db +3` for slightly louder clicks on `analyze`, `refit` or
`preview`. The default is 0 dB. Peak protection scales the whole mix
when needed, preserving the selected click-to-music ratio.

```sh
traktor-beatthis analyze "Dead Disco.flac" --out fresh.json --click-out fresh.flac --click-db +3
```

Each preview starts from the original FLAC listed in the plan.
It does not embed Traktor markers. Supply your own FLAC. Audio stays local.
SoundFile decodes each FLAC at its original sample rate.
[Beat This!](https://github.com/CPJKU/beat_this) handles downmixing,
resampling and inference with `Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)`.
The first run downloads `final0.ckpt` from `cloud.cp.jku.at` into
`checkpoints/beat_this-final0.ckpt` under the Torch hub directory
(`uv run python -c 'import torch; print(torch.hub.get_dir())'`).
Keep that trusted cache for offline analysis, e.g. `uv run --offline
traktor-beatthis analyze track.flac --out track.json`. `--offline` only
controls uv; missing weights will still cause Torch to attempt a download.
No fallback predictions. On Linux, PyPI Torch can install several GB of
CUDA libraries even when running entirely on CPU. No GPU is required.

To measure real predictions against clicks independently of grid fitting:

```sh
RUN_MODEL=1 uv run pytest -m model -s
```

## Automatic correction during breakdowns

New analyses and refits automatically check for brief runs of extra beats.
To update a saved plan and hear the result without rerunning inference:

```sh
traktor-beatthis refit song.json --out filtered.json --click-out filtered.flac
```

The filter looks for unusually short intervals mixed with regular beats
and conflicting downbeats. It requires two stable bars on each side that
independently predict the same whole-bar count. It can correct multiple
separated passages. A consistent faster pulse, a long gap or unclear
context won't trigger this correction. The detector sees timestamps only;
it cannot distinguish every genuine musical change from an error.

Each inferred passage is printed and recorded in `options.automatic_bridges`.
These plans always return **2 (review)**, even when the files were written
successfully. Compare with `refit --no-auto` to disable the filter.

Older schema 2 plans still work with `preview`. Refitting them runs the
automatic filter on the original detections.

The filter also checks for two peaks less than 120 ms apart. It can
exclude one when nearby intervals establish a stable pulse, the timing
clearly favors the other peak and the rejected peak has no downbeat
support. Schema 4 records these raw indices in `options.duplicate_indices`.
Residuals omit those duplicates. The original timestamps stay available.

Long runs of downbeat labels two beats away from the proposed one are
reported as ranges. `--replace-grid` can keep the continuous pulse when
the two interpretations differ only by half a bar, with no inferred beats,
abrupt interval jumps or timing errors over 40 ms. It retains the fitted
bar count throughout, projecting the dominant phase back to the first
supported bar. This preserves beat timing but the one may land on three.
Check phrase alignment by ear. Odd shifts and gaps in bar evidence still
block this exception.

Schemas 2–4 retain the original `beats` and `downbeats`. `accepted`,
`excluded` and `aligned_downbeats` refer to raw indices. Anchors use
the proposed beat count; `grid_to_raw` maps each proposed beat back to
the detector or `null` for inferred clicks. Errors exclude the interior
of each bridge, where there is no verified correspondence.

## Reading a plan

Schema 1 contains source identity (including SHA-256), duration in seconds,
sample rate, model and package provenance, options, raw beat/downbeat
seconds, and fit results. All indices are zero-based into `beats`.
`phase` is the downbeat residue modulo four. A pickup can appear as bar
zero; `9.1` means bar nine, beat one. Each `[index, seconds]` anchor starts
a tempo segment except the last, which closes the supported range.
No clicks are extrapolated. Preview keeps the source underneath the
clicks and limits peak amplitude to 0.95.

The fitter aligns downbeats within 70 ms and checks meter and interval
jumps. It preserves detection indices across suspect gaps and marks those
plans for review. A median-slope line gets the first try. Otherwise the
fitter splits at sustained timing errors, favoring downbeats and keeping
at least four beat intervals per segment. Each pair defines a continuous
line with BPM `60 * Δindex / Δseconds`. Reconstruction uses anchors rounded
to nanoseconds. Median, p95 and maximum absolute errors include excluded
outliers. The default target is 20 ms; change it with `--target-ms` on
analyze or refit. The plan is validated against the source and recomputed
fit on preview. Refit reuses raw observations without model inference.

`ready` means the fit passed automated checks. The model can still pick
the wrong beat or bar. Listen through tempo changes and compare the accents
with the music. Review warnings are timed; don't rely on the displayed
phase beyond a suspect gap.

Exit codes: **0** success, **2** review or skipped export, **1** error.
Review plans are saved and can be previewed if at least two beats exist.
Files publish individually using a temporary sibling and a no-replace
hard link; use a filesystem supporting hard links. Existing files, aliases
and dangling symlinks are refused.

Read a copy of a Traktor Pro 4 NML v20 collection by entry number.
`inspect` prints each nested grid tempo and position without track names
or paths. It cannot verify how Traktor will import an edited map.

```sh
uv run traktor-beatthis inspect baseline.nml
# Reserved interface: returns 1 for unavailable integration on a ready plan.
uv run traktor-beatthis export song.json --collection baseline.nml --out candidate.nml
```

`--replace-grid` cannot override this gate. No candidate is produced.
Batch handling waits for a verified single-track reload.

Original code: MIT. See [upstream review](docs/validation.md#upstream-review).
