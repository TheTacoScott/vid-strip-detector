"""Fast, disposable review renders.

Each timeline item becomes one or more short chunks, composited entirely inside
ffmpeg (static artwork is drawn once with Pillow) and encoded in parallel with
x264 ultrafast. The chunks are then joined without re-encoding.

Audio: video A is mixed to mono in the left channel, video B in the right. A
paused side is silent.
"""

import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .media import MediaError, VideoInfo
from .metrics import Metrics, Step, run_measured
from .timeline import COMMON, ONLY_A, ONLY_B

SAMPLE_RATE = 48000
CHUNK_SECONDS = 20

BACKGROUND = (18, 18, 20)
TEXT = (240, 240, 240)
MUTED = (150, 150, 155)
COMMON_COLOUR = (95, 100, 110)
A_COLOUR = (255, 140, 20)
B_COLOUR = (40, 160, 255)
IGNORED_COLOUR = (45, 45, 50)
OUTLINE_ALPHA = 140  # the playing-side outline lets the picture show through

HEADER = 56
LABELS = 28
CLOCKS = 28
TIMELINE = 90
BAR_X = 40
BAR_HEIGHT = 26

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
BOLD = FONT_DIR / "DejaVuSans-Bold.ttf"
MONO = FONT_DIR / "DejaVuSansMono-Bold.ttf"


def timecode(seconds: float) -> str:
    millis = round(seconds * 1000)
    hours, millis = divmod(millis, 3600000)
    minutes, millis = divmod(millis, 60000)
    return f"{hours:02d}:{minutes:02d}:{millis / 1000:06.3f}"


def font(size, path=BOLD):
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default(size)


def fit(draw, text, text_font, width):
    """Shorten text from the middle until it fits."""
    if draw.textlength(text, font=text_font) <= width:
        return text
    keep = len(text)
    while keep > 4:
        keep -= 1
        short = text[:keep // 2] + "…" + text[-(keep - keep // 2):]
        if draw.textlength(short, font=text_font) <= width:
            return short
    return text[:keep]


@dataclass
class Project:
    a: VideoInfo
    b: VideoInfo
    rate: Fraction
    n_a: int
    n_b: int
    result: object
    pane_width: int = 1280

    @property
    def ui(self):
        """Overlay scale: grows with the panes, but at half the rate."""
        return 0.5 + self.pane_width / 1280

    def px(self, value):
        """An overlay dimension in output pixels, kept even for the encoder."""
        return round(value * self.ui / 2) * 2

    @property
    def pane_top(self):
        return self.px(HEADER) + self.px(LABELS)

    @property
    def pane_height(self):
        height = round(self.pane_width * self.a.height / self.a.width / 2) * 2
        return min(max(height, self.pane_width // 3), self.pane_width)

    @property
    def size(self):
        return (self.pane_width * 2,
                self.pane_top + self.pane_height + self.px(CLOCKS) + self.px(TIMELINE))

    def seconds(self, frames):
        return frames / float(self.rate)


def bar_layout(top: int, width: int, ui: float):
    """(left edge, usable width, bar height, y of bar A, y of bar B)."""
    left, height = round(BAR_X * ui), round(BAR_HEIGHT * ui / 2) * 2
    return (left, width - left - round(10 * ui), height,
            top, top + height + round(12 * ui))


def draw_bars(draw, project: Project, top: int, width: int, ui: float = 1.0):
    """Overview of both videos: grey is shared, colour is unique."""
    left, span, bar, y_a, y_b = bar_layout(top, width, ui)
    scale = span / max(project.n_a, project.n_b)
    rows = (
        ("A", project.n_a, project.result.only_a, A_COLOUR, y_a),
        ("B", project.n_b, project.result.only_b, B_COLOUR, y_b),
    )
    for name, frames, unique, colour, y in rows:
        draw.text((12 * ui, y + bar / 2), name, font=font(round(18 * ui)),
                  fill=colour, anchor="lm")
        draw.rectangle([left, y, left + frames * scale, y + bar],
                       fill=IGNORED_COLOUR)
        for strip in project.result.strips:
            start = strip.a_start if name == "A" else strip.b_start
            x0 = left + start * scale
            x1 = left + (start + strip.length) * scale
            draw.rectangle([x0, y, max(x1 - 1, x0), y + bar], fill=COMMON_COLOUR)
        for item in unique:
            if item.blank:
                continue
            x0 = left + item.start * scale
            x1 = left + item.end * scale
            draw.rectangle([x0, y, max(x1, x0 + 2), y + bar], fill=colour)
    return scale


def save_overview(project: Project, path, width=1600):
    image = Image.new("RGB", (width, 150), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((12, 18), "grey = in both    orange = only in A    blue = only in B",
              font=font(16), fill=TEXT, anchor="lm")
    draw_bars(draw, project, 44, width)
    longest = project.seconds(max(project.n_a, project.n_b))
    for step in range(11):
        x = BAR_X + (width - BAR_X - 10) * step / 10
        anchor = "ra" if step == 10 else "la" if step == 0 else "ma"
        draw.text((x, 120), timecode(longest * step / 10)[:8], font=font(13, MONO),
                  fill=MUTED, anchor=anchor)
    image.save(path)


def draw_chrome(project: Project, item, number: int, total: int):
    """Static artwork for one item, transparent where moving video shows."""
    width, height = project.size
    pane_w, pane_h = project.pane_width, project.pane_height
    top, px = project.pane_top, project.px
    header, labels, clocks = px(HEADER), px(LABELS), px(CLOCKS)
    image = Image.new("RGBA", (width, height), BACKGROUND + (255,))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, top, width - 1, top + pane_h - 1], fill=(0, 0, 0, 0))

    colour, title = {
        COMMON: (COMMON_COLOUR, "IN BOTH"),
        ONLY_A: (A_COLOUR, "ONLY IN A"),
        ONLY_B: (B_COLOUR, "ONLY IN B"),
    }[item.kind]
    if item.note:
        title += f"  ({item.note})"
    draw.rectangle([0, 0, width, header - 1], fill=colour)
    ink = (255, 255, 255) if item.kind == COMMON else (0, 0, 0)
    draw.text((px(16), header / 2), title, font=font(px(30)), fill=ink, anchor="lm")
    seconds = project.seconds(item.length)
    draw.text((width - px(16), header / 2), f"#{number}/{total}   {seconds:.2f}s",
              font=font(px(20)), fill=ink, anchor="rm")

    for side, (name, info, channel, side_colour) in enumerate((
            ("A", project.a, "left audio", A_COLOUR),
            ("B", project.b, "right audio", B_COLOUR))):
        x = side * pane_w
        playing = item.kind in (COMMON, ONLY_A if name == "A" else ONLY_B)
        label = f"{name} ({channel})  {Path(info.path).name}"
        draw.text((x + px(10), header + labels / 2),
                  fit(draw, label, font(px(15)), pane_w - px(20)),
                  font=font(px(15)), fill=side_colour, anchor="lm")
        start = item.a_start if name == "A" else item.b_start
        y = top + pane_h + clocks / 2
        if playing:
            end = timecode(project.seconds(start + item.length))
            draw.text((x + pane_w - px(10), y),
                      f"strip {timecode(project.seconds(start))} → {end}",
                      font=font(px(13), MONO), fill=MUTED, anchor="rm")
            if item.kind != COMMON:
                draw.rectangle([x, top, x + pane_w - 1, top + pane_h - 1],
                               outline=side_colour + (OUTLINE_ALPHA,), width=px(2))
        else:
            draw.rectangle([x, top, x + pane_w - 1, top + pane_h - 1],
                           fill=(0, 0, 0, 165))
            centre = (x + pane_w / 2, top + pane_h / 2)
            draw.text((centre[0], centre[1] - px(18)), "❚❚ PAUSED", font=font(px(40)),
                      fill=TEXT, anchor="mm")
            other = "A" if name == "B" else "B"
            draw.text((centre[0], centre[1] + px(28)),
                      f"{other} has footage that {name} lacks",
                      font=font(px(18)), fill=TEXT, anchor="mm")
            draw.text((x + px(10), y), f"held at {timecode(project.seconds(start))}",
                      font=font(px(15), MONO), fill=MUTED, anchor="lm")
    draw.line([pane_w, top, pane_w, top + pane_h], fill=(255, 255, 255, 255), width=2)

    bars_top = top + pane_h + clocks + px(10)
    scale = draw_bars(draw, project, bars_top, width, project.ui)
    left, _, bar, y_a, y_b = bar_layout(bars_top, width, project.ui)
    # Outline the current strip on the bar(s) that are playing.
    playheads = []
    for name, start, y in (("A", item.a_start, y_a), ("B", item.b_start, y_b)):
        x = left + start * scale
        if item.kind in (COMMON, ONLY_A if name == "A" else ONLY_B):
            draw.rectangle([x, y - 3, max(x + item.length * scale, x + 2),
                            y + bar + 3], outline=(255, 255, 255, 255), width=2)
            playheads.append((name, y, True))
        else:
            playheads.append((name, y, False))
    return image, scale, playheads


@dataclass
class Chunk:
    item: object
    chrome: Path
    scale: float
    playheads: list
    offset: int   # frames into the item
    length: int
    output: Path


def pane_inputs(project: Project, item, offset: int, length: int, threads: int):
    """ffmpeg inputs and filter chains producing the two panes as [v0] and [v1].

    Covers `length` frames starting `offset` frames into a timeline item; a
    paused side repeats the frame it is held on. Also returns (pane x, source
    seconds) for each side that is playing.
    """
    rate = project.rate
    pane_w, pane_h = project.pane_width, project.pane_height
    duration = project.seconds(length)
    inputs, chains, clocks = [], [], []
    for index, (name, info, start, frames) in enumerate((
            ("A", project.a, item.a_start, project.n_a),
            ("B", project.b, item.b_start, project.n_b))):
        playing = item.kind in (COMMON, ONLY_A if name == "A" else ONLY_B)
        frame = start + offset if playing else start
        frame = min(max(frame, 0), frames - 1)
        # Seek a hair early so rounding never skips the wanted frame.
        seek = max(0.0, info.video_offset + project.seconds(frame) - 0.002)
        inputs += ["-threads", str(threads), "-ss", f"{seek:.6f}",
                   "-t", f"{(duration if playing else 0) + 1:.6f}", "-i", info.path]
        steps = [f"fps=fps={rate}:start_time=0"]
        if not playing:
            steps.append("trim=end_frame=1")
        steps += [
            "scale=w='trunc(iw*sar/2)*2':h=ih",
            f"scale={pane_w}:{pane_h}:force_original_aspect_ratio=decrease"
            ":flags=fast_bilinear",
            f"pad={pane_w}:{pane_h}:(ow-iw)/2:(oh-ih)/2",
            "setsar=1", "format=yuv420p",
        ]
        if playing:
            steps.append("tpad=stop=-1:stop_mode=clone")
            clocks.append((index * pane_w, project.seconds(frame)))
        else:
            steps.append("loop=loop=-1:size=1:start=0")
        steps.append(f"setpts=N/({rate})/TB")
        chains.append(f"[{index}:V:0]{','.join(steps)}[v{index}]")
    return inputs, chains, clocks


def _chunk_command(project: Project, chunk: Chunk, threads: int):
    item, rate = chunk.item, project.rate
    pane_w, pane_h = project.pane_width, project.pane_height
    top, px = project.pane_top, project.px
    width, height = project.size
    duration = project.seconds(chunk.length)

    command = ["ffmpeg", "-v", "error", "-nostdin", "-y"]
    inputs, chains, clocks = pane_inputs(project, item, chunk.offset, chunk.length, threads)
    command += inputs

    command += ["-i", str(chunk.chrome)]
    graph = (f"[v0][v1]hstack,pad={width}:{height}:0:{top}[panes];"
             "[panes][2:v]overlay=format=yuv420[base]")
    for x, seconds in clocks:
        graph_clock = (
            f"drawtext=fontfile={MONO}:fontsize={px(17)}:fontcolor=white:"
            f"x={x + px(10)}:y={top + pane_h + px(6)}:text='%{{pts\\:hms\\:{seconds:.6f}}}'")
        graph += f";[base]{graph_clock}[base]"
    label = "base"
    left, _, bar, _, _ = bar_layout(0, width, project.ui)
    head = 2  # playhead width
    for number, (name, y, playing) in enumerate(chunk.playheads):
        start = item.a_start if name == "A" else item.b_start
        x = left + (start + (chunk.offset if playing else 0)) * chunk.scale
        speed = float(rate) * chunk.scale if playing else 0.0
        # A playhead often moves about a pixel a second. To glide rather than
        # hop, it is drawn into a slightly wider sprite whose edge columns fade
        # by the sub-pixel remainder. The sprite itself sits on even columns,
        # the finest step a yuv420 overlay can take.
        position = f"({x - head / 2:.4f}+{{t}}*{speed:.6f})"
        edge = f"mod({position.format(t='T')},2)"
        graph += (
            f";color=c=black:s={head + 2}x{bar + 10}:r={rate},format=yuva420p,"
            f"geq=lum=235:cb=128:cr=128:"
            f"a='255*clip(min(X+1,{edge}+{head})-max(X,{edge}),0,1)'[head{number}]"
            f";[{label}][head{number}]overlay="
            f"x='2*floor({position.format(t='t')}/2)':y={y - 5}"
            f":eval=frame:format=yuv420[step{number}]")
        label = f"step{number}"

    command += [
        "-filter_complex", ";".join(chains) + ";" + graph,
        "-map", f"[{label}]", "-frames:v", str(chunk.length), "-an",
        # Source chapters would otherwise be copied in and stretch the chunk's
        # duration, which wrecks the timestamps when chunks are joined.
        "-map_chapters", "-1", "-map_metadata", "-1",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
        "-pix_fmt", "yuv420p", "-threads", str(threads),
        "-video_track_timescale", "90000", str(chunk.output),
    ]
    return command


def _run(command, attempts=1):
    """Run ffmpeg; return (CPU seconds, retries needed)."""
    spent = 0.0
    for attempt in range(attempts):
        code, errors, cpu = run_measured(command)
        spent += cpu
        if code == 0:
            return spent, attempt
        if attempt + 1 < attempts:
            time.sleep(2 * (attempt + 1))
    raise MediaError(f"ffmpeg failed:\n{errors.strip()[-3000:]}")


# Network shares occasionally fail a read ("Device or resource busy").
ATTEMPTS = 3


def _run_chunk(command):
    start = time.monotonic()
    cpu, retries = _run(command, ATTEMPTS)
    return time.monotonic() - start, cpu, retries


def extract_audio(info: VideoInfo, path: Path, step=None):
    """Decode a whole audio track to raw mono samples on disk."""
    start = time.monotonic()
    if not info.has_audio:
        return np.zeros(0, np.int16)
    cpu, _ = _run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", info.path,
                   "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
                   "-af", "aresample=async=1", "-f", "s16le", str(path)], ATTEMPTS)
    if step:
        step.wall, step.cpu = time.monotonic() - start, cpu
        step.media = info.duration
    if path.stat().st_size == 0:
        return np.zeros(0, np.int16)
    return np.memmap(path, np.int16, mode="r")


def _audio_slice(track, info, start_seconds, count):
    """`count` samples starting at a video timestamp; silence outside the track."""
    out = np.zeros(count, np.int16)
    first = round((start_seconds + info.video_offset - info.audio_offset) * SAMPLE_RATE)
    lo, hi = max(first, 0), min(first + count, len(track))
    if hi > lo:
        out[lo - first:hi - first] = track[lo:hi]
    fade = min(240, count // 2)  # 5 ms, to avoid clicks at cuts
    if fade:
        ramp = np.linspace(0, 1, fade)
        out[:fade] = out[:fade] * ramp
        out[-fade:] = out[-fade:] * ramp[::-1]
    return out


def write_audio(project: Project, items, tracks, path: Path):
    frames = 0
    with open(path, "wb") as handle:
        for item in items:
            # Cumulative rounding keeps audio locked to video over long renders.
            begin = round(project.seconds(frames) * SAMPLE_RATE)
            frames += item.length
            count = round(project.seconds(frames) * SAMPLE_RATE) - begin
            stereo = np.zeros((count, 2), np.int16)
            if item.kind in (COMMON, ONLY_A):
                stereo[:, 0] = _audio_slice(
                    tracks[0], project.a, project.seconds(item.a_start), count)
            if item.kind in (COMMON, ONLY_B):
                stereo[:, 1] = _audio_slice(
                    tracks[1], project.b, project.seconds(item.b_start), count)
            handle.write(stereo.tobytes())


def write_chapters(project: Project, items, path: Path):
    lines = [";FFMETADATA1"]
    frames = 0
    for number, item in enumerate(items, 1):
        start = round(project.seconds(frames) * 1000)
        frames += item.length
        title = {COMMON: "both", ONLY_A: "ONLY A", ONLY_B: "ONLY B"}[item.kind]
        if item.note:
            title += f" {item.note.lower()}"
        lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={start}",
                  f"END={round(project.seconds(frames) * 1000)}",
                  f"title={number}. {title}"]
    path.write_text("\n".join(lines) + "\n")


def encode_audio(project: Project, items, tracks, work: Path, metrics, phase) -> Path:
    raw = work / "audio.raw"
    with metrics.step(phase, "mix audio (during encode, python)"):
        write_audio(project, items, tracks, raw)
    encoded = work / "audio.m4a"
    with metrics.step(phase, "compress audio (during encode)") as step:
        step.cpu, _ = _run([
            "ffmpeg", "-v", "error", "-nostdin", "-y",
            "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "2", "-i", str(raw),
            "-c:a", "aac", "-aac_coder", "fast", "-b:a", "160k", str(encoded)])
    return encoded


def _chunk_metrics(project, chunks, results, encode, workers, threads):
    """Summarise chunk timings, split by how many videos each chunk decodes."""
    encode.cpu = sum(cpu for _, cpu, _ in results.values())
    encode.media = project.seconds(sum(c.length for c in chunks))
    retries = sum(r for _, _, r in results.values())
    busy = 100 * encode.cpu / (encode.wall * (os.cpu_count() or 1))
    encode.note = (f"{len(chunks)} chunks, {workers} at once x {threads} threads, "
                   f"cores {busy:.0f}% busy" + (f", {retries} retries" if retries else ""))
    for name, wanted in (("chunks with both playing", True),
                         ("chunks with one side paused", False)):
        picked = [n for n, c in enumerate(chunks) if (c.item.kind == COMMON) == wanted]
        if not picked:
            continue
        child = encode.children.setdefault(name, Step(name))
        video = project.seconds(sum(chunks[n].length for n in picked))
        wall = sum(results[n][0] for n in picked)
        child.cpu = sum(results[n][1] for n in picked)
        child.note = (f"{len(picked)} chunks, {video:.0f}s video; per video second: "
                      f"{child.cpu / video:.2f} CPU-s, {wall / video:.2f}s of one worker")


def render(project: Project, items, output: Path, tracks, work: Path, progress=None,
           metrics: Metrics = None):
    """Render timeline items to an MP4 at `output`, using `work` for scratch."""
    metrics = metrics or Metrics()
    phase = f"render {output.name}"
    total_seconds = project.seconds(sum(item.length for item in items))
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    chunk_frames = max(1, round(CHUNK_SECONDS * float(project.rate)))
    chunks = []
    with metrics.step(phase, "draw overlay artwork (python)") as step:
        for number, item in enumerate(items, 1):
            image, scale, playheads = draw_chrome(project, item, number, len(items))
            chrome = work / f"chrome{number:05d}.png"
            image.save(chrome, compress_level=1)
            for offset in range(0, item.length, chunk_frames):
                chunks.append(Chunk(
                    item, chrome, scale, playheads, offset,
                    min(chunk_frames, item.length - offset),
                    work / f"chunk{len(chunks):06d}.mp4"))

    step.note = f"{len(items)} images"

    cores = os.cpu_count() or 4
    workers = max(1, min(cores // 2, len(chunks)))
    threads = max(1, cores // workers)
    # The audio is encoded alongside the video rather than after it.
    encode = metrics.get(phase, "encode video chunks")
    results = {}
    with ThreadPoolExecutor(1) as side, ThreadPoolExecutor(workers) as pool:
        audio = side.submit(encode_audio, project, items, tracks, work, metrics, phase)
        with metrics.step(phase, encode.name):
            futures = {pool.submit(_run_chunk, _chunk_command(project, c, threads)): n
                       for n, c in enumerate(chunks)}
            try:
                for done, future in enumerate(as_completed(futures), 1):
                    results[futures[future]] = future.result()
                    if progress:
                        progress(done, len(chunks))
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise
        audio = audio.result()
    _chunk_metrics(project, chunks, results, encode, workers, threads)

    listing = work / "chunks.txt"
    listing.write_text("".join(f"file '{c.output.name}'\n" for c in chunks))
    chapters = work / "chapters.txt"
    write_chapters(project, items, chapters)
    # Join straight into the destination (often a network share) so the video
    # is only written once; the temporary name hides unfinished files.
    partial = output.with_name(output.stem + ".partial.mp4")
    try:
        with metrics.step(phase, "join and write to destination") as step:
            step.cpu, _ = _run([
                "ffmpeg", "-v", "error", "-nostdin", "-y",
                "-f", "concat", "-safe", "0", "-i", str(listing),
                "-i", str(audio), "-i", str(chapters),
                "-map", "0:v", "-map", "1:a", "-map_metadata", "2",
                "-map_chapters", "2", "-c", "copy", str(partial)])
            os.replace(partial, output)
        size = output.stat().st_size / 1e6
        step.note = f"{size:.0f} MB, {size / max(step.wall, 1e-3):.0f} MB/s"
    finally:
        partial.unlink(missing_ok=True)
    shutil.rmtree(work)
    metrics.get(phase).media = total_seconds
