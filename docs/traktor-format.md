# Traktor Pro 4: experimental NML v20 updates, reload unverified

## Observed NML v20 (read-only)

One edited FLAC matched a Traktor Pro 4 collection entry by metadata and
all three cue records. Sanitized excerpt:

```xml
<TEMPO BPM="159.764709" BPM_QUALITY="100.000000"/>
<CUE_V2 NAME="Beat Marker" DISPL_ORDER="0" TYPE="4" START="101244.804382"
        LEN="0.000000" REPEATS="-1" HOTCUE="-1">
  <GRID BPM="159.764709"/>
</CUE_V2>
<CUE_V2 NAME="Beat Marker" DISPL_ORDER="0" TYPE="4" START="210530.518668"
        LEN="0.000000" REPEATS="-1" HOTCUE="-1">
  <GRID BPM="140.000000"/>
</CUE_V2>
```

The track-level BPM alone loses the second tempo. All 96 type-4 cues
in this sample had one GRID child and HOTCUE="-1". The two START values
agree with FLAC cue positions; milliseconds yield 291.000006 beats
between markers at the first tempo. That interval is not a multiple of
four, so treating each marker as a new bar would be unsafe. The
[manual](https://docs.native-instruments.com/online-guides/traktor-pro-manual/en/global-concepts)
describes markers setting tempo until the next marker. Exact build,
time origin, bar phase, locks, shared slots, sidecars and import precedence
still need controlled testing. No generated map has passed a clean reload.

## Read-only FLAC comparison

In a user-supplied pair, all compressed audio frames and decoded PCM
matched (12,195,120 stereo frames, 44.1 kHz). Only the `BPM` and `TRAKTOR4`
Vorbis comments changed. Padding shrank by 163 bytes. The original already
had Traktor metadata. These are observations from one song, not a format
contract.

`TRAKTOR4` decoded with standard basE91. The observed container starts
with `DMRT` (reversed `TRMD`); records have a reversed four-byte label,
little-endian payload length and child count. In `DATA`, `CUEP` grew
from 60 to 176 bytes. The following are selected decoded values; the
two doubles are shown raw, with milliseconds a working hypothesis:

| Copy | BPM comment | HBPM float | CUEP name | type-like integer | double 1 | double 2 |
|---|---:|---:|---|---:|---:|---:|
| Before | 70 | 70.077232 | AutoGrid | 4 | 2150.568 | 0 |
| After | 160 | 159.764709 | n.n. | 5 | 0 | 13699.171 |
| After | | | Beat Marker | 4 | 101244.804 | 0 |
| After | | | Beat Marker | 4 | 210530.519 | 0 |

The `TRN3` payload was identical (17,812 bytes). Other nested fields also
changed, including `BITR`, `ANDB`, `PCDB`, `PKDB` and a new `TKEY`; no
no-edit save to isolate noise. The two named markers are 109.285714 s
apart if interpreted as milliseconds: consistent with 291 beats at
159.764706 BPM **or** 255 at 140 BPM. No independent per-marker BPM
was identified in the FLAC. The matching NML above resolves the displayed
tempos. FLAC-only transfer remains untested. No FLAC writes.

## Controlled fixture

The following is **input truth only**:

| zero-based beat | file seconds | sample (48 kHz) | bar | BPM |
|---:|---:|---:|---:|---:|
|0|1|48000|1|120|
|32|17|816000|9|128|
|64|32|1536000|17|120|

The user reported that a fresh FLAC-only import retained both marker
positions but displayed 159.765 BPM at both. This single observation
motivates testing the NML separately; it does not establish precedence
for all settings or builds.

## Capture on a Mac

1. Use a disposable macOS account and an empty Traktor profile with no
   shared library, sync or watched folders. Never point it at a working
   collection. Record macOS and Traktor About version/build, settings and
   absolute paths (replace private prefixes consistently). Generate the
   fixture per README. Keep the original outside the profile; import a
   **copy** at a fixed path. Save `truth.json` outside Traktor.
2. Locate the actual Root Dir in Preferences → File Management and record
   the collection path. With Traktor fully quit, snapshot the entire root,
   the test audio directory and NI application support directories, including
   databases, backups and hidden files. For each snapshot keep a file inventory,
   timestamps, extended attributes, audio tags and hashes. Example for each
   directory, with `ROOT` set to the actual path and `SNAP` a fresh path
   outside it:
   ```sh
   ditto "$ROOT" "$SNAP"
   (cd "$SNAP" && find . -type f -exec shasum -a 256 {} + | LC_ALL=C sort) > "$SNAP.sha"
   (cd "$SNAP" && ls -laTR@ && xattr -lr .) > "$SNAP.meta"
   ```
   Compare `metaflac --list` on the audio copies if available. Record
   any changes to FLAC bytes separately. Disable automatic analysis on
   load/import where possible; log every analysis choice and lock state.
3. Load the copy. Establish **one** unlocked marker at 1.000 s / 120 BPM;
   remove any others, check the accented one. Assign hotcue **2** named
   `Verse` at 5.000 s and store an eight-beat loop at 9.000–13.000 s in
   slot **5**. Quit and snapshot `A`. Reopen and quit with no edits for `A0`.
4. Reopen, add a grid marker at 17.000 s and set only its section to
   128.000 BPM. Verify section one is unchanged. Quit and capture `B`.
   Repeat at 32.000 s / 120.000 BPM for `C`. Record exact controls used,
   displayed start times, BPMs, phase and slot assignments with screenshots.
   Disable snapping for placement if needed. Use separate forks of C for
   lock-only, one-beat phase change and a grid marker assigned a named slot
   (if supported). Change one variable per save.
5. Compare `diff -u A.sha A0.sha`, then A0/B and B/C, metadata and
   changed file contents. Compare the entire target entry and all linked
   records by ID and location, including playlists. Check repeated saves
   before classifying noise. Test timing hypotheses against **all three**
   positions and tempo deltas. Leave unexplained fields opaque.

**Smallest initial handoff:** sanitized complete fixture ENTRYs from A, A0,
B and C with NML root/version, linked records that changed, a list of other
changed files, build and action notes. Keep IDs consistent and numeric
values intact. No music, whole library, credentials or profile needed.

## Isolated import proof (Traktor reload not run)

For the shortest test, use an empty test profile containing **only**
`click.flac` and capture A as described above. Keep the 120 BPM
marker within 1 ms of 1.000 s, with no hotcue assigned to the marker.
Use a copy of that closed collection as `baseline.nml`:

```sh
uv run traktor-beatthis proof --collection baseline.nml --out candidate.nml
uv run traktor-beatthis inspect candidate.nml
```

This diagnostic only generates the hardcoded three-section map in a
new file. It requires one v20 entry with the fixture filename, one
baseline marker and the expected tempo. It does not authenticate the
audio or install the result. Never use a personal collection for this test.

Start with A and generate a separate candidate from truth only after
establishing a layout. Require an explicit semantic diff allowlist, preserving
unknowns, unrelated entries, playlists, ratings, slots, loops and locks.
Skip ambiguous full volume/path matches, locked grids and unpreservable
shared cues; require deliberate replacement and test idempotence.

In a **fresh** disposable profile at the same audio location, restore
baseline audio bytes, no analysis cache, tags from B/C or prior collection.
First run A alone as a negative control (only one tempo). Repeat from clean
state for candidate: quit, place a copy at the configured collection path
in the empty root, start with automatic analysis off. Record actual paths,
settings, prompts and conflict choices (abort on unexpected reanalysis).
If testing UI import separately, log the exact menu, file and metadata
precedence. Inspect bars 1/9/17, beats either side, hotcue and loop. Quit,
reopen and repeat; retain screenshots and a new closed snapshot. If NML
fails, isolate additional state one file at a time from fresh profiles.
Keep export disabled until repeatable. Roll back by discarding the test
profile and restoring the untouched baseline snapshot and its audio copy.

## Closed collection transaction (single FLAC with `--replace-grid`)

Only the track TEMPO BPM attribute and unassigned, recognized grid cues
are eligible for changes. Byte spans are patched and checked against an
independent expected XML tree. The macOS installer checks the process list,
locks the original file, checks for changed bytes, verifies a timestamped
backup and staged candidate, rechecks audio and Traktor, and atomically
renames the staged file. Tested on temporary files only. Keep other writers
closed: the lock is advisory. The transaction preserves permission bits,
but filesystem ACLs and extended attributes have not been validated.

Rollback: quit Traktor, save the current collection separately, then copy
the exact printed `collection.nml.<timestamp>.bak` back to the configured
`collection.nml` path. Reopen and check the track. Restoring that file
rolls back the whole collection, including subsequent unrelated edits.

## Playback log (unrun)

Following [Advanced Usage Tutorials](https://docs.native-instruments.com/online-guides/traktor-pro-manual/en/advanced-usage-tutorials),
set a steady house track on A as master, record BPM, select BeatSync on
B and enable Quantize. Listen across both changes, jump to Verse, recall
slot 5, then trigger an eight-beat auto-loop at 15 s across 17 s (expected
end 18.875 s). Check accented ones against A through repeats and exit.
Repeat after reload. With a legally supplied live track, check verse,
chorus, transition and a loop crossing a tempo change. Log build, track,
master BPM, sync mode, problem timestamps, phase drift and reload outcome.
