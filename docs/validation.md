# Validation

Linux x86-64, CPython 3.11.18, uv 0.13.10. Dependency resolution also
checked for Apple Silicon; macOS execution unrun.

* `uv sync`, `uv lock --check --offline` and offline pytest passed.
  Cases include steady tempo, jitter, pickup, acceleration, sparse or
  inconsistent evidence, dropped/doubled beats, isolated timing errors,
  malformed plans, stale audio, reconstructed clicks, and no-clobber writes.
* Generated the FLAC, refit truth and rendered a WAV. All 96 ground-truth
  beats reconstructed exactly. Three markers: 1.000 s / 120, 17.000 s / 128,
  32.000 s / 120. Median/p95/max 0/0/0 ms. These results measure the fitter.
  A 160-beat linear interval ramp from 550 to 420 ms at the default target
  produced 16 segments, maximum error 14.717 ms.
* Verified Beat This! 1.1.0 constructor, return order and Torch 2.8 CPU
  audio path. A separate compatibility check with untrained weights
  (`checkpoint_path=None`) returned two NumPy arrays. The CLI only uses
  final0. After allowing the checkpoint host, the CPU test ran with the
  trained model. In disjoint ±70 ms windows: 96 matched beats, 0 missed,
  3 extra (median/p95/max 0/15/23.75 ms). Downbeats: 16 matched, 8 missed,
  29 extra (0/16.25/20 ms). Smoke-test completion does not imply good
  musical phase.
* On the supplied recording, final0 detected 349 beats and 97 downbeats.
  The proposal had 42 segments; median/p95/max residuals 7.5/118/430 ms.
  Suspected half/double timing near 29.52 s, 66–77 s and 210–212 s.
  Status **review**. A stereo click preview was rendered; listening unrun.
* A user-provided FLAC pair was compared read-only after the initial
  tests; see [decoded observations](traktor-format.md#read-only-flac-comparison).
  The corresponding NML v20 collection confirmed two nested section BPMs.
  Read-only parsing is tested on a sanitized excerpt. Traktor was unavailable.
  No manual capture, candidate import, reload, sync, looping or listening
  test performed. No build, master BPM or problem timestamps to report.
  An in-memory candidate was constructed on the matching entry; the
  uploaded collection was not changed. Synthetic tests cover selection,
  marker preservation, lock and slot refusals, idempotence, isolated proof,
  backup verification and interruption. Only `test-install` allows an
  interactive replacement. Automatic installation is disabled pending
  controlled reload, lock, phase and playback evidence on macOS.

## Upstream review

Beat This! 1.1.0 (MIT package) is used directly. No upstream source code
or weights are vendored. Reviewed:

* [mixxx-beatthis](https://github.com/Slickytail/mixxx-beatthis/blob/3efec2b6cc154ee5746c01aab272bb0c41c334fe/detector/postprocessing.py):
  constant regions, phase adjustment, rational BPM snapping and octave
  folding. No license identified at this revision. No copying; preserve
  local tempos and flag suspected octave changes.
* [warp-markers](https://github.com/naomiaro/warp-markers/blob/5dd52d5106de28a4777a64f2cb55705a9917abc8/05-messy-data/robust.js)
  (MIT): interval and adjacent ratio diagnostics. Implemented independently
  in NumPy to keep Python-only operation and vertical time-error bounds.
* [CueIt](https://github.com/CurePortal/Cueit/blob/f08ae3ef2979bb3e9e2c3d89279f631a7e25a65d/cueit/exporters.py)
  (MIT): its Python routine creates a new NML with one tempo and ordinary
  cues. It does not demonstrate preservation or flexible-grid import.

[beatgrid](https://github.com/tha23rd/beatgrid) remains a possible future
comparison after listening tests.

The [traktor-mcp reader](https://github.com/yerayfdzp/traktor-mcp/blob/HEAD/traktor_mcp/nml.py)
also describes `ENTRY LOCK="1"`. Treat lock indications conservatively;
no lock-only paired capture has confirmed the behavior on this build.
