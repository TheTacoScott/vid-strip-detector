# video-strip-detector

> **AI disclosure:** this is AI driven slop. full stop. i described what i
> wanted, a robot typed it, i watched the videos and went "outstanding". it only
> exists to make my [grey17](https://github.com/TheTacoScott/grey17) fan edit
> software better. if it does something useful for you too, that's wild, and
> also not on purpose.

Finds the video strips two videos have in common, and the strips that exist in
only one of them, then renders a side-by-side review video. Audio is ignored for
matching.

## Usage

    python3 -m stripdetect ORIGINAL.mp4 COPY.mp4

Needs Python 3.10+, `ffmpeg`/`ffprobe`, the packages in `requirements.txt`, and
(for the overlay text) the DejaVu fonts.

Output goes to `stripdetect-output/<A>__vs__<B>/`. Set `STRIPDETECT_OUTPUT` to
use another parent directory, or `--out` to name the exact directory.

| File           | Contents                                                      |
|----------------|---------------------------------------------------------------|
| `diff.mp4`     | Both videos from start to end, for scrubbing                  |
| `overview.png` | One timeline bar per video: shared vs. unique                 |
| `report.txt`   | Timestamps of every unique and shared strip                   |
| `report.json`  | The same, machine readable                                    |
| `timings.txt`  | Time spent in each phase and step (also printed at the end)   |
| `stats.yaml`   | Inputs, match results, outputs and timings                    |

## Reviewing in a browser

    python3 -m stripdetect.serve ORIGINAL.mp4 COPY.mp4 --host 0.0.0.0

Then open `http://<this machine>:8765/` in Chrome. The page shows the analysis
progressing and unlocks when it is done. To compare other videos, restart the
server with them; an open page notices and asks you to reload. An output directory from an
earlier run can be given instead of two videos. Nothing is rendered up front:
the two videos are transcoded side by side in 2 second segments as you watch or
jump around, a few segments ahead, and cached in
`~/.cache/stripdetect/segments`. The page draws the overlays, timeline bars and
list of differences.

* space play/pause, left/right 5 s (with shift 30 s), `,` `.` one frame
* `p` / `n` previous / next difference
* `1` `2` `3` listen to A, both (A left, B right) or B
* `f` full screen; click or drag either timeline bar to jump

There is no authentication. Without `--host` the server is only reachable from
the machine it runs on.

## Reading diff.mp4

* A is on the left (audio in the left channel), B on the right (right channel).
* **IN BOTH**: both sides play in step.
* **ONLY IN A / ONLY IN B**: that side plays, the other is dimmed, paused and
  silent.
* **MOVED / REPEAT**: shared footage that sits in a different order, or appears
  more than once. It is shown at its position in A.
* The bars at the bottom show where you are in each video.
* Each strip is a chapter, so a player's next/previous chapter keys jump between
  differences.

The encode is deliberately fast and large (x264 ultrafast). It is for review,
not for keeping.

## Options

    --render diff,unique,common   which videos to make ("none" for reports only);
                                  unique = just the differences, with lead-in
    --pane-width 1280             width of each side (video is twice as wide)
    --context 2                   lead-in seconds for unique.mp4
    --min-unique 0.5              ignore unique slivers shorter than this
    --min-strip 1.0               ignore shared runs shorter than this

See `--help` for the matching thresholds.

## How it works

1. Both videos are resampled to a common frame rate. Each frame gets a 64-bit
   perceptual hash and a 32x32 normalised thumbnail.
2. A few frames per second are compared against every frame of the other video,
   and good matches vote for time offsets.
3. Each voted offset is checked frame by frame (hash distance, then thumbnail
   correlation), giving runs of matching frames.
4. The best runs are kept. Whatever no run covers is unique to that video.

Fingerprints are cached in `~/.cache/stripdetect`.

## Limitations

* Speed changes (for example a 25 fps speed-up) are not handled.
* Heavy cropping, mirroring or large overlays will read as different footage.
* A difference shorter than `--max-gap` (0.25 s), or a change to a small part of
  the picture, can be absorbed into a shared strip.

## Tests

    python3 -m unittest discover tests

The tests also need PyYAML.
