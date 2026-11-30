"""Command line entry point: python3 -m stripdetect A B"""

import argparse
import json
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

from . import match, render, stats, timeline
from .fingerprint import fingerprint_video
from .media import MediaError, probe
from .metrics import Metrics

DEFAULT_OUTPUT = Path(os.environ.get("STRIPDETECT_OUTPUT") or "stripdetect-output")
DEFAULT_CACHE = Path.home() / ".cache" / "stripdetect"
MAX_RATE = Fraction(30000, 1001)
MODES = ("unique", "diff", "common")


_last_status = 0.0


def status(message, done=False):
    """Live line on a terminal; otherwise a line at most every 10 seconds."""
    global _last_status
    if sys.stderr.isatty():
        print(f"\r\033[K{message}", end="\n" if done else "", file=sys.stderr, flush=True)
    elif done or time.monotonic() - _last_status >= 10:
        _last_status = time.monotonic()
        print(message, file=sys.stderr, flush=True)


def safe_name(path):
    """A file stem that is also legal on Windows."""
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", Path(path).stem)[:60].strip(" .") or "video"


def analysis_rate(a, b, requested):
    if requested:
        return Fraction(requested).limit_denominator(1001)
    rate = max(a.fps, b.fps)
    # Halve high frame rates; cap oddities at 30.
    while rate > 31:
        rate /= 2
    return min(rate.limit_denominator(1001), Fraction(30))


def describe(result, rate, n_a, n_b, name_a, name_b):
    def when(frame):
        return render.timecode(frame / float(rate))

    def length(frames):
        return f"{frames / float(rate):8.2f}s"

    lines = [f"A: {name_a}  ({when(n_a)})", f"B: {name_b}  ({when(n_b)})", ""]
    for title, spans in (("ONLY IN A", result.only_a), ("ONLY IN B", result.only_b)):
        shown = [s for s in spans if not s.blank]
        lines.append(f"{title}: {len(shown)} strip(s), "
                     f"{length(sum(s.end - s.start for s in shown)).strip()}")
        lines += [f"  {when(s.start)} → {when(s.end)}  {length(s.end - s.start)}"
                  for s in shown]
        blank = len(spans) - len(shown)
        if blank:
            lines.append(f"  (plus {blank} unmatched black/solid stretch(es), ignored)")
        lines.append("")
    lines.append(f"IN BOTH: {len(result.strips)} strip(s)")
    if result.strips:
        lines.append(f"  {'A':27}   {'B':27}   {'length':>9}  similarity")
    lines += [
        f"  {when(s.a_start)} → {when(s.a_end)}   {when(s.b_start)} → {when(s.b_end)}"
        f"   {length(s.length)}  {s.score:.3f}"
        for s in result.strips
    ]
    return "\n".join(lines) + "\n"


def to_json(result, rate, a, b, n_a, n_b, settings):
    def seconds(frame):
        return round(frame / float(rate), 3)

    def spans(items):
        return [{"start": seconds(s.start), "end": seconds(s.end),
                 "start_frame": s.start, "end_frame": s.end, "blank": s.blank}
                for s in items]

    return {
        "a": {"path": a.path, "duration": seconds(n_a)},
        "b": {"path": b.path, "duration": seconds(n_b)},
        "analysis_fps": str(rate),
        "settings": asdict(settings),
        "common": [
            {"a_start": seconds(s.a_start), "a_end": seconds(s.a_end),
             "b_start": seconds(s.b_start), "b_end": seconds(s.b_end),
             "a_start_frame": s.a_start, "b_start_frame": s.b_start,
             "frames": s.length, "similarity": round(s.score, 4)}
            for s in result.strips],
        "only_a": spans(result.only_a),
        "only_b": spans(result.only_b),
    }


def parse_args(argv):
    defaults = match.Settings()
    parser = argparse.ArgumentParser(
        prog="stripdetect",
        description="Find the video strips two videos share, and those unique to each.")
    parser.add_argument("a", help="video A (left side, left audio channel)")
    parser.add_argument("b", help="video B (right side, right audio channel)")
    parser.add_argument("-o", "--out", type=Path,
                        help=f"output directory (default: {DEFAULT_OUTPUT}/<A>__vs__<B>; "
                             "set STRIPDETECT_OUTPUT to change the parent)")
    parser.add_argument("--render", default="diff",
                        help="comma list of diff (everything), unique (differences "
                             "only), common, or none (default: %(default)s)")
    parser.add_argument("--context", type=float, default=2.0,
                        help="seconds of shared lead-in before each unique strip in "
                             "unique.mp4 (default: %(default)s)")
    parser.add_argument("--pane-width", type=int, default=1280,
                        help="width of each side in the renders; the video is twice "
                             "this wide (default: %(default)s)")
    parser.add_argument("--fps", help="analysis and render frame rate "
                                      "(default: from the inputs, at most 30)")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE,
                        help="fingerprint cache (default: %(default)s)")

    tuning = parser.add_argument_group("matching")
    for flag, name, kind, text in (
            ("--min-strip", "min_strip", float, "shortest shared strip, seconds"),
            ("--min-unique", "min_unique", float, "shortest unique strip, seconds"),
            ("--max-gap", "max_gap", float, "bad frames bridged inside a strip, seconds"),
            ("--similarity", "similarity", float, "per-frame correlation needed, 0-1"),
            ("--strip-similarity", "strip_similarity", float,
             "average correlation needed for a strip, 0-1"),
            ("--hash-distance", "hash_distance", int, "pHash bits allowed to differ")):
        tuning.add_argument(flag, dest=name, type=kind, default=getattr(defaults, name),
                            help=f"{text} (default: %(default)s)")
    args = parser.parse_args(argv)

    args.modes = [m.strip() for m in args.render.split(",") if m.strip() != "none"]
    unknown = set(args.modes) - set(MODES)
    if unknown:
        parser.error(f"unknown render mode(s): {', '.join(sorted(unknown))}")
    if args.pane_width < 320 or args.pane_width % 2:
        parser.error("--pane-width must be an even number, at least 320")
    args.settings = match.Settings(**{
        name: getattr(args, name)
        for name in ("min_strip", "min_unique", "max_gap", "similarity",
                     "strip_similarity", "hash_distance")})
    return args


def run(args, notify=None):
    """Analyse (and render) one pair; returns the output directory.

    `notify(stage, side=None, fraction=None)` is told about progress, with
    stage "fingerprint" (per side "a" or "b") then "match".
    """
    notify = notify or (lambda *args, **kwargs: None)
    metrics = Metrics()
    started = metrics.started
    with metrics.step("probe inputs"):
        a, b = probe(args.a), probe(args.b)
    rate = analysis_rate(a, b, args.fps)
    out = args.out or DEFAULT_OUTPUT / f"{safe_name(a.path)}__vs__{safe_name(b.path)}"
    out.mkdir(parents=True, exist_ok=True)

    def elapsed():
        return f"[{time.monotonic() - started:.0f}s]"

    seen = {"A": 0.0, "B": 0.0}

    def fingerprint(name, info):
        def progress(seconds):
            seen[name] = seconds
            notify("fingerprint", name.lower(),
                   min(seconds / max(info.duration, 1e-9), 1.0))
            status(f"fingerprinting: A {seen['A']:.0f}s/{a.duration:.0f}s, "
                   f"B {seen['B']:.0f}s/{b.duration:.0f}s")

        path = ("fingerprint", f"video {name}")
        with metrics.step(*path) as step:
            result = fingerprint_video(info, rate, args.cache, progress, metrics, path)
        step.media = len(result) / float(rate)
        notify("fingerprint", name.lower(), 1.0)
        status(f"fingerprinted {name}: {len(result)} frames {elapsed()}", done=True)
        return result

    for name in "AB":
        metrics.get("fingerprint", f"video {name}")
    with metrics.step("fingerprint") as phase, ThreadPoolExecutor(2) as pool:
        prints = list(pool.map(fingerprint, ("A", "B"), (a, b)))
    phase.media = sum(len(p) for p in prints) / float(rate)
    n_a, n_b = len(prints[0]), len(prints[1])

    status("matching…")
    notify("match")
    with metrics.step("match"):
        result = match.find_strips(*prints, float(rate), args.settings, metrics)
    status(f"matched at {float(rate):.3f} fps {elapsed()}", done=True)

    with metrics.step("write reports and overview"):
        summary = describe(result, rate, n_a, n_b, Path(a.path).name, Path(b.path).name)
        (out / "report.txt").write_text(summary, encoding="utf-8-sig")
        (out / "report.json").write_text(json.dumps(
            to_json(result, rate, a, b, n_a, n_b, args.settings), indent=2))
        project = render.Project(a, b, rate, n_a, n_b, result, args.pane_width)
        render.save_overview(project, out / "overview.png")
    print(summary)

    rendered = []
    if args.modes:
        walk = timeline.build_timeline(
            result, n_a, n_b,
            max(1, round(args.settings.min_unique * float(rate))))
        with tempfile.TemporaryDirectory(prefix="stripdetect-") as temp:
            temp = Path(temp)
            tracks = None
            for mode in args.modes:
                items = timeline.select_items(walk, mode, round(args.context * float(rate)))
                target = out / f"{mode}.mp4"
                if not items:
                    target.unlink(missing_ok=True)
                    status(f"{mode}.mp4 skipped: nothing to show", done=True)
                    continue
                if tracks is None:
                    status("decoding audio…")
                    steps = [metrics.get("decode audio", f"video {n}") for n in "AB"]
                    with metrics.step("decode audio"), ThreadPoolExecutor(2) as pool:
                        tracks = list(pool.map(
                            render.extract_audio, (a, b),
                            (temp / "a.raw", temp / "b.raw"), steps))
                    status(f"decoded audio {elapsed()}", done=True)

                def progress(done, total, mode=mode):
                    status(f"rendering {mode}.mp4: {done}/{total} chunks")

                with metrics.step(f"render {target.name}"):
                    render.render(project, items, target, tracks, temp / mode,
                                  progress, metrics)
                status(f"rendered {mode}.mp4 {elapsed()}", done=True)
                rendered.append(target)

    metrics.finish()
    timings = metrics.report()
    (out / "timings.txt").write_text(timings, encoding="utf-8-sig")
    (out / "stats.yaml").write_text(stats.to_yaml(stats.collect(
        a, b, n_a, n_b, rate, result, asdict(args.settings), rendered, metrics)),
        encoding="utf-8")
    print(timings)
    print(f"Output: {out}   ({time.monotonic() - started:.0f}s)")
    return out


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except (MediaError, OSError) as error:
        print(f"\nerror: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0
