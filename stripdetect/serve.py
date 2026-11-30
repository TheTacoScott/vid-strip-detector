"""Review a comparison in a web browser, transcoding only what gets watched.

    python3 -m stripdetect.serve OUTPUT_DIR

OUTPUT_DIR is a directory a previous run wrote report.json into. The server
sends a page, the diff timeline, and short fragmented MP4 segments of the two
videos side by side (A in the left audio channel, B in the right). Segments are
rendered when first asked for, a few more are rendered ahead, and all are
cached. Overlays are drawn by the page, not burned into the video.

There is no authentication: it listens on this machine only unless --host says
otherwise.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import match, render, timeline
from .media import MediaError, probe

WEB = Path(__file__).with_name("web")
PAGES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
SEGMENT_SECONDS = 2.0
PREFETCH = 5
DEFAULT_CACHE = Path.home() / ".cache" / "stripdetect" / "segments"
RENDER_VERSION = 1
# Constrained baseline, level 5.1: must match what segment_command asks for.
# Audio is FLAC because it has no encoder padding: segments join sample exactly.
CODECS = 'video/mp4; codecs="avc1.42c033, flac"'


@dataclass(frozen=True)
class Segment:
    item: int     # index into the timeline items
    offset: int   # frames into that item
    length: int   # frames
    start: int    # frames from the start of the review timeline


def split_segments(items, frames_per_segment):
    """Cut every item into segments, so no segment spans two items."""
    segments, start = [], 0
    for number, item in enumerate(items):
        offset = 0
        while offset < item.length:
            length = min(frames_per_segment, item.length - offset)
            # Fold a very short tail into this segment.
            if item.length - offset - length < frames_per_segment // 4:
                length = item.length - offset
            segments.append(Segment(number, offset, length, start))
            start += length
            offset += length
    return segments


class Review:
    """The diff timeline of one comparison, rebuilt from its report.json."""

    def __init__(self, directory, pane_width):
        report = json.loads((Path(directory) / "report.json").read_text())
        rate = Fraction(report["analysis_fps"])
        a, b = probe(report["a"]["path"]), probe(report["b"]["path"])
        n_a, n_b = (round(report[k]["duration"] * float(rate)) for k in "ab")
        strips = [match.Strip(s["a_start_frame"], s["b_start_frame"], s["frames"],
                              s["similarity"]) for s in report["common"]]
        spans = [[match.Span(s["start_frame"], s["end_frame"], s["blank"])
                  for s in report[key]] for key in ("only_a", "only_b")]
        result = match.Result(strips, *spans)
        sliver = max(1, round(report["settings"]["min_unique"] * float(rate)))
        self.items = timeline.build_timeline(result, n_a, n_b, sliver)
        self.project = render.Project(a, b, rate, n_a, n_b, result, pane_width)
        self.segments = split_segments(
            self.items, max(1, round(SEGMENT_SECONDS * float(rate))))

    def describe(self):
        """Everything the page needs. Times are frames at `fps`."""
        p = self.project
        unique = {"a": p.result.only_a, "b": p.result.only_b}
        return {
            "fps": float(p.rate),
            "paneWidth": p.pane_width,
            "paneHeight": p.pane_height,
            "codecs": CODECS,
            "videos": {
                "a": {"name": Path(p.a.path).name, "frames": p.n_a},
                "b": {"name": Path(p.b.path).name, "frames": p.n_b},
            },
            "strips": [asdict(s) for s in p.result.strips],
            "unique": {side: [asdict(s) for s in spans if not s.blank]
                       for side, spans in unique.items()},
            "items": [asdict(i) for i in self.items],
            "segments": [[s.start, s.length] for s in self.segments],
        }


def segment_command(review: Review, segment: Segment, output: Path, threads: int):
    """ffmpeg command for one self contained fragmented MP4 segment."""
    project, item = review.project, review.items[segment.item]
    rate = project.rate
    # Cumulative rounding, so neighbouring segments neither overlap nor gap.
    first, after = (round(project.seconds(frame) * render.SAMPLE_RATE)
                    for frame in (segment.start, segment.start + segment.length))
    samples = after - first
    inputs, chains, _ = render.pane_inputs(
        project, item, segment.offset, segment.length, threads)

    for side, (name, info) in enumerate((("a", project.a), ("b", project.b))):
        playing = item.kind in (timeline.COMMON, f"only_{name}")
        if playing and info.has_audio:
            # Mono, starting at the same instant as the picture.
            source = (f"[{side}:a:0]aresample={render.SAMPLE_RATE}:async=1:first_pts=0,"
                      "aformat=channel_layouts=mono,apad")
        else:
            source = f"anullsrc=r={render.SAMPLE_RATE}:cl=mono"
        chains.append(f"{source},atrim=end_sample={samples},asetpts=N/SR/TB[s{side}]")
    chains += [f"[v0][v1]hstack,trim=end_frame={segment.length}[video]",
               "[s0][s1]join=inputs=2:channel_layout=stereo,"
               "aformat=sample_fmts=s16[audio]"]

    return [
        "ffmpeg", "-v", "error", "-nostdin", "-y", *inputs,
        "-filter_complex", ";".join(chains),
        "-map", "[video]", "-map", "[audio]",
        "-map_chapters", "-1", "-map_metadata", "-1",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
        "-profile:v", "baseline", "-level", "5.1", "-pix_fmt", "yuv420p",
        "-r", str(rate), "-threads", str(threads),
        "-c:a", "flac", "-compression_level", "0", "-strict", "experimental",
        "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
        "-video_track_timescale", str(rate.numerator), "-f", "mp4", str(output),
    ]


class Renderer:
    """Renders segments on a few worker threads, most urgent first.

    A requested segment beats any read-ahead, and the newest request beats
    older ones, so a jump is served immediately. One worker is kept free of
    read-ahead for exactly that reason.
    """

    def __init__(self, review: Review, cache: Path, workers=None):
        self.review = review
        cores = os.cpu_count() or 4
        self.workers = workers or max(2, cores // 3)
        self.threads = max(2, cores // self.workers)
        p = review.project
        identity = [RENDER_VERSION, SEGMENT_SECONDS, p.pane_width, str(p.rate),
                    [asdict(i) for i in review.items]]
        for info in (p.a, p.b):
            stat = Path(info.path).stat()
            identity.append([info.path, stat.st_size, stat.st_mtime_ns])
        key = hashlib.sha1(json.dumps(identity).encode()).hexdigest()[:20]
        self.directory = Path(cache) / key
        self.directory.mkdir(parents=True, exist_ok=True)
        for stale in self.directory.glob("*.partial"):
            stale.unlink(missing_ok=True)

        self._changed = threading.Condition()
        self._wanted = []      # requested segment numbers, newest last
        self._ahead = []       # read-ahead segment numbers, next first
        self._busy = set()
        self._ahead_busy = 0
        self._errors = {}
        self._closed = False
        self._threads = [threading.Thread(target=self._work, daemon=True)
                         for _ in range(self.workers)]
        for thread in self._threads:
            thread.start()

    def path(self, number) -> Path:
        return self.directory / f"{number:06d}.mp4"

    def get(self, number, timeout=60) -> Path:
        """Block until segment `number` exists, then return its file."""
        target = self.path(number)
        last = len(self.review.segments)
        deadline = time.monotonic() + timeout
        with self._changed:
            self._errors.pop(number, None)
            if not target.exists() and number not in self._busy:
                if number in self._wanted:
                    self._wanted.remove(number)
                self._wanted.append(number)
            self._ahead = [n for n in range(number + 1, min(number + 1 + PREFETCH, last))
                           if not self.path(n).exists()]
            self._changed.notify_all()
            while not target.exists():
                if number in self._errors:
                    raise MediaError(self._errors[number])
                if self._closed or time.monotonic() > deadline:
                    raise MediaError(f"gave up waiting for segment {number}")
                self._changed.wait(0.5)
        return target

    def _next(self):
        while self._wanted:
            number = self._wanted.pop()
            if number not in self._busy and not self.path(number).exists():
                return number, False
        if self._ahead_busy < self.workers - 1:
            while self._ahead:
                number = self._ahead.pop(0)
                if number not in self._busy and not self.path(number).exists():
                    return number, True
        return None

    def _work(self):
        while True:
            with self._changed:
                job = self._next()
                while job is None and not self._closed:
                    self._changed.wait()
                    job = self._next()
                if self._closed:
                    return
                number, ahead = job
                self._busy.add(number)
                self._ahead_busy += ahead
            error = None
            target = self.path(number)
            partial = target.with_suffix(".partial")
            try:
                render._run(segment_command(
                    self.review, self.review.segments[number], partial, self.threads),
                    render.ATTEMPTS)
                os.replace(partial, target)
            except (MediaError, OSError) as failure:
                error = str(failure)
                print(f"segment {number} failed: {error}", file=sys.stderr, flush=True)
            finally:
                partial.unlink(missing_ok=True)
                with self._changed:
                    self._busy.discard(number)
                    self._ahead_busy -= ahead
                    if error:
                        self._errors[number] = error
                    self._changed.notify_all()

    def close(self):
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        for thread in self._threads:
            thread.join(timeout=30)


def make_server(review: Review, renderer: Renderer, host: str, port: int):
    description = json.dumps(review.describe()).encode()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            path = self.path.partition("?")[0]
            segment = re.fullmatch(r"/segment/(\d{1,7})\.mp4", path)
            try:
                if path in PAGES:
                    name, kind = PAGES[path]
                    self._send((WEB / name).read_bytes(), kind)
                elif path == "/timeline.json":
                    self._send(description, "application/json")
                elif segment and int(segment[1]) < len(review.segments):
                    started = time.monotonic()
                    data = renderer.get(int(segment[1])).read_bytes()
                    waited = time.monotonic() - started
                    self._send(data, "video/mp4",
                               {"Server-Timing": f"render;dur={waited * 1000:.0f}"})
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page moved on before the answer arrived
            except (MediaError, OSError) as error:
                print(f"{path}: {error}", file=sys.stderr, flush=True)
                self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR)

        def _send(self, body, kind, headers=None):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="stripdetect.serve", description="Review a comparison in a web browser.")
    parser.add_argument("directory", type=Path,
                        help="output directory containing report.json")
    parser.add_argument("--host", default="127.0.0.1",
                        help="address to listen on; 0.0.0.0 allows other machines "
                             "(no authentication) (default: %(default)s)")
    parser.add_argument("--port", type=int, default=8765, help="(default: %(default)s)")
    parser.add_argument("--pane-width", type=int, default=1280,
                        help="width of each side (default: %(default)s)")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE,
                        help="segment cache (default: %(default)s)")
    parser.add_argument("--clear-cache", action="store_true",
                        help="discard this comparison's cached segments first")
    args = parser.parse_args(argv)
    if args.pane_width < 320 or args.pane_width % 2:
        parser.error("--pane-width must be an even number, at least 320")
    try:
        review = Review(args.directory, args.pane_width)
        renderer = Renderer(review, args.cache)
        if args.clear_cache:
            shutil.rmtree(renderer.directory)
            renderer.directory.mkdir(parents=True)
        server = make_server(review, renderer, args.host, args.port)
    except (MediaError, OSError, KeyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{len(review.items)} strips, {len(review.segments)} segments")
    print(f"Listening on http://{args.host}:{server.server_port}/  (Ctrl+C to stop)",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        renderer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
