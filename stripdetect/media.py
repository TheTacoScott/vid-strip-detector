"""Thin wrappers around ffmpeg / ffprobe."""

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


class MediaError(RuntimeError):
    pass


@dataclass
class VideoInfo:
    path: str
    duration: float
    fps: Fraction
    width: int
    height: int
    # Stream start times relative to the container start, in seconds.
    video_offset: float
    audio_offset: float
    has_audio: bool


def probe(path) -> VideoInfo:
    path = str(Path(path).resolve())
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", path],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise MediaError(f"ffprobe failed for {path}: {result.stderr.strip()}")
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    video = next(
        (s for s in streams
         if s.get("codec_type") == "video"
         and not s.get("disposition", {}).get("attached_pic")),
        None,
    )
    if video is None:
        raise MediaError(f"no video stream in {path}")
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    fmt = data.get("format", {})
    fmt_start = float(fmt.get("start_time", 0) or 0)

    def offset(stream):
        if stream is None:
            return 0.0
        return float(stream.get("start_time", fmt_start) or fmt_start) - fmt_start

    fps = Fraction(0)
    for key in ("avg_frame_rate", "r_frame_rate"):
        num, _, den = video.get(key, "0/0").partition("/")
        if int(num) and int(den or 1):
            fps = Fraction(int(num), int(den or 1))
            break
    if not fps:
        fps = Fraction(30)

    return VideoInfo(
        path=path,
        duration=float(video.get("duration") or fmt.get("duration") or 0),
        fps=fps,
        width=int(video["width"]),
        height=int(video["height"]),
        video_offset=offset(video),
        audio_offset=offset(audio),
        has_audio=audio is not None,
    )
