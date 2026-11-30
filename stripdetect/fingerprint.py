"""Turn a video into per-frame fingerprints.

Every video is resampled to a common analysis frame rate, so frame index i
always means time i / rate. Each frame gets:

* a 64-bit perceptual hash (DCT pHash), used for fast candidate search
* a normalised 32x32 thumbnail, used to verify candidates
* its mean brightness and a "flat" flag (black / solid frames carry no
  identity, and their hashes are noise)
"""

import hashlib
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.fft import dctn

from .media import MediaError, VideoInfo
from .metrics import Metrics, wait_measured

DECODE_SIZE = 64
THUMB_SIZE = 32
FLAT_STDDEV = 5.0
CHUNK = 512
CACHE_VERSION = 1


@dataclass
class Fingerprints:
    hashes: np.ndarray  # uint64 [n]
    thumbs: np.ndarray  # float32 [n, 1024], zero mean, unit length
    means: np.ndarray   # float32 [n]
    flat: np.ndarray    # bool [n]

    def __len__(self):
        return len(self.hashes)


def fingerprint_frames(frames: np.ndarray) -> Fingerprints:
    """Fingerprint a stack of DECODE_SIZE x DECODE_SIZE grayscale frames."""
    n = len(frames)
    small = frames.reshape(n, THUMB_SIZE, 2, THUMB_SIZE, 2).astype(np.float32)
    small = small.mean(axis=(2, 4))

    coefficients = dctn(small, axes=(1, 2), norm="ortho")[:, :8, :8].reshape(n, 64)
    # The DC term only encodes brightness; leave it out of the median.
    median = np.median(coefficients[:, 1:], axis=1, keepdims=True)
    bits = np.packbits(coefficients > median, axis=1)
    hashes = bits.view(">u8").reshape(n).astype(np.uint64)

    pixels = small.reshape(n, -1)
    means = pixels.mean(axis=1)
    centred = pixels - means[:, None]
    norms = np.linalg.norm(centred, axis=1)
    flat = norms / THUMB_SIZE < FLAT_STDDEV
    thumbs = centred / np.maximum(norms, 1e-6)[:, None]
    return Fingerprints(hashes, thumbs.astype(np.float32), means, flat)


def _concat(parts):
    return Fingerprints(*(
        np.concatenate([getattr(p, name) for p in parts])
        for name in ("hashes", "thumbs", "means", "flat")
    ))


def _decode(info: VideoInfo, rate: Fraction, progress, metrics, path) -> Fingerprints:
    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", info.path,
        "-map", "0:V:0", "-an", "-sn",
        "-vf", f"setpts=PTS-STARTPTS,fps={rate},"
               f"scale={DECODE_SIZE}:{DECODE_SIZE}:flags=area,format=gray",
        "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
    ]
    frame_bytes = DECODE_SIZE * DECODE_SIZE
    parts = []
    done = 0
    waiting = metrics.get(*path, "waiting on ffmpeg (read + decode)")
    hashing = metrics.get(*path, "hashing frames (python)")
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors) as proc:
            while True:
                with metrics.step(*path, waiting.name):
                    data = proc.stdout.read(frame_bytes * CHUNK)
                count = len(data) // frame_bytes
                if count == 0:
                    break
                frames = np.frombuffer(data, np.uint8, count * frame_bytes)
                with metrics.step(*path, hashing.name):
                    parts.append(fingerprint_frames(
                        frames.reshape(count, DECODE_SIZE, DECODE_SIZE)))
                done += count
                if progress:
                    progress(done / float(rate))
            waiting.cpu = wait_measured(proc)
        if proc.returncode != 0:
            errors.seek(0)
            raise MediaError(
                f"ffmpeg failed on {info.path}: {errors.read().decode(errors='replace')}")
    if not parts:
        raise MediaError(f"no frames decoded from {info.path}")
    return _concat(parts)


def fingerprint_video(info: VideoInfo, rate: Fraction, cache_dir=None,
                      progress=None, metrics=None, path=("fingerprint",)) -> Fingerprints:
    metrics = metrics or Metrics()
    cache_file = None
    if cache_dir:
        stat = Path(info.path).stat()
        key = f"{CACHE_VERSION}|{info.path}|{stat.st_size}|{stat.st_mtime_ns}|{rate}"
        cache_file = Path(cache_dir) / (hashlib.sha1(key.encode()).hexdigest() + ".npz")
        if cache_file.exists():
            metrics.get(*path).note = "from cache"
            with np.load(cache_file) as data:
                return Fingerprints(data["hashes"], data["thumbs"],
                                    data["means"], data["flat"])
    result = _decode(info, rate, progress, metrics, path)
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename: an interrupted run must not leave half a file.
        partial = cache_file.with_suffix(".partial.npz")
        np.savez(partial, hashes=result.hashes, thumbs=result.thumbs,
                 means=result.means, flat=result.flat)
        partial.replace(cache_file)
    return result
