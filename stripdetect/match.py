"""Find the strips two fingerprinted videos have in common.

A shared strip is a diagonal run in the (frame in A, frame in B) plane, i.e.
a stretch where frame i of A matches frame i + offset of B. So:

1. Seed: compare a few frames per second of each video against every frame of
   the other, and let the good hits vote for offsets.
2. Verify: walk each voted offset densely and collect gap-tolerant runs.
3. Select: greedily keep the best runs that explain frames not yet explained.
4. Whatever is left uncovered on either side is unique to that video.

All ranges are half open, in analysis frames.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .fingerprint import Fingerprints
from .metrics import Metrics


@dataclass
class Settings:
    hash_distance: int = 14      # max differing pHash bits (of 64)
    similarity: float = 0.90     # min thumbnail correlation for one frame
    strip_similarity: float = 0.94  # min average correlation for a strip
    min_strip: float = 1.0       # seconds; shorter shared runs are ignored
    max_gap: float = 0.25        # seconds of bad frames tolerated in a strip
    min_unique: float = 0.5      # seconds; shorter unique slivers are ignored
    seeds_per_second: float = 4.0
    matches_per_seed: int = 8
    max_offsets: int = 4000
    flat_brightness: float = 12.0  # max brightness gap between two flat frames


@dataclass(frozen=True)
class Strip:
    a_start: int
    b_start: int
    length: int
    score: float  # average thumbnail correlation

    @property
    def a_end(self):
        return self.a_start + self.length

    @property
    def b_end(self):
        return self.b_start + self.length


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    blank: bool = False


@dataclass
class Result:
    strips: list
    only_a: list
    only_b: list


def true_runs(mask: np.ndarray):
    """[(start, end)] for each run of True values."""
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def bridge_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    """Fill False runs of at most max_gap that sit between True values."""
    out = mask.copy()
    runs = true_runs(mask)
    for (_, end), (start, _) in zip(runs, runs[1:]):
        if start - end <= max_gap:
            out[end:start] = True
    return out


def _correlate(a: Fingerprints, b: Fingerprints, ia: np.ndarray, ib: np.ndarray):
    out = np.empty(len(ia), np.float32)
    for lo in range(0, len(ia), 8192):
        hi = lo + 8192
        out[lo:hi] = np.einsum("ij,ij->i", a.thumbs[ia[lo:hi]], b.thumbs[ib[lo:hi]])
    return out


def _seed_votes(a, b, stride, separation, cfg):
    """Count votes for offsets (b index - a index) from sparse frames of a."""
    votes = Counter()
    seeds = np.arange(0, len(a), stride)
    seeds = seeds[~a.flat[seeds]]
    targets = np.flatnonzero(~b.flat)
    if not len(targets):
        return votes
    target_hashes = b.hashes[targets]
    for seed in seeds:
        distance = np.bitwise_count(target_hashes ^ a.hashes[seed])
        near = targets[distance <= cfg.hash_distance]
        if not len(near):
            continue
        corr = _correlate(a, b, np.full(len(near), seed), near)
        keep = corr >= cfg.similarity
        near, corr = near[keep], corr[keep]
        picked = np.empty(0, np.int64)
        # Best first, skipping neighbours of an earlier pick, so that repeats
        # of the same content elsewhere in the video also get a vote.
        for j in near[np.argsort(-corr, kind="stable")]:
            if len(picked) and np.min(np.abs(picked - j)) <= separation:
                continue
            picked = np.append(picked, j)
            votes[int(j - seed)] += 1
            if len(picked) >= cfg.matches_per_seed:
                break
    return votes


def _diagonal(a, b, offset, cfg):
    """Per-frame match results along one offset.

    Returns (first a index, matched mask, correlation, informative mask), or
    None if the offset does not overlap.
    """
    lo = max(0, -offset)
    hi = min(len(a), len(b) - offset)
    if hi <= lo:
        return None
    ia = np.arange(lo, hi)
    ib = ia + offset
    flat_a, flat_b = a.flat[ia], b.flat[ib]
    informative = ~flat_a & ~flat_b
    close = informative & (
        np.bitwise_count(a.hashes[ia] ^ b.hashes[ib]) <= cfg.hash_distance)
    corr = np.zeros(len(ia), np.float32)
    corr[close] = _correlate(a, b, ia[close], ib[close])
    blank_match = flat_a & flat_b & (
        np.abs(a.means[ia] - b.means[ib]) <= cfg.flat_brightness)
    matched = (close & (corr >= cfg.similarity)) | blank_match
    return lo, matched, corr, informative & matched


def _candidates(a, b, offsets, min_len, max_gap, cfg):
    cache = {}

    def diagonal(offset):
        if offset not in cache:
            cache[offset] = _diagonal(a, b, offset, cfg)
        return cache[offset]

    found = []
    for offset in sorted(offsets):
        for stale in [k for k in cache if k < offset - 1]:
            del cache[stale]
        centre = diagonal(offset)
        if centre is None:
            continue
        lo, matched, corr, informative = centre
        exact_quality = np.where(informative, corr - cfg.similarity, 0.0)
        matched, corr, informative = matched.copy(), corr.copy(), informative.copy()
        # Allow one frame of jitter: different source frame rates rarely land
        # on exactly the same phase after resampling.
        for neighbour in (offset - 1, offset + 1):
            other = diagonal(neighbour)
            if other is None:
                continue
            other_lo, o_matched, o_corr, o_informative = other
            start = max(lo, other_lo)
            end = min(lo + len(matched), other_lo + len(o_matched))
            if end <= start:
                continue
            here = slice(start - lo, end - lo)
            there = slice(start - other_lo, end - other_lo)
            matched[here] |= o_matched[there]
            informative[here] |= o_informative[there]
            corr[here] = np.maximum(corr[here], o_corr[there])

        for start, end in true_runs(bridge_gaps(matched, max_gap)):
            if end - start < min_len:
                continue
            good = informative[start:end]
            if good.sum() < min_len / 2:
                continue  # nothing but blank frames: no evidence of identity
            score = float(corr[start:end][good].mean())
            if score < cfg.strip_similarity:
                continue
            quality = float(exact_quality[start:end].sum())
            found.append((quality, lo + start, lo + start + offset, end - start, score))
    return found


def _select(candidates, n_a, n_b, min_len):
    covered_a = np.zeros(n_a, bool)
    covered_b = np.zeros(n_b, bool)
    chosen = []
    for _, a_start, b_start, length, score in sorted(
            candidates, key=lambda c: (-c[0], -c[3], c[1], c[2])):
        used_a = covered_a[a_start:a_start + length]
        used_b = covered_b[b_start:b_start + length]
        for start, end in true_runs(~(used_a & used_b)):
            # Shave short overlaps with already chosen strips off both ends.
            overlap = used_a[start:end] | used_b[start:end]
            runs = true_runs(overlap)
            head = runs[0][1] if runs and runs[0][0] == 0 else 0
            tail = (runs[-1][1] - runs[-1][0]
                    if runs and runs[-1][1] == end - start else 0)
            if head < min_len:
                start += head
            if tail < min_len:
                end -= tail
            if end - start < min_len:
                continue
            chosen.append(Strip(a_start + start, b_start + start, end - start, score))
        for strip in chosen[::-1]:
            if strip.a_start < a_start or strip.a_end > a_start + length:
                break
            covered_a[strip.a_start:strip.a_end] = True
            covered_b[strip.b_start:strip.b_end] = True
    return sorted(chosen, key=lambda s: (s.a_start, s.b_start)), covered_a, covered_b


def _unique(covered, flat, min_len):
    return [
        Span(start, end, blank=bool(flat[start:end].mean() >= 0.9))
        for start, end in true_runs(~covered)
        if end - start >= min_len
    ]


def find_strips(a: Fingerprints, b: Fingerprints, rate: float,
                cfg: Settings = None, metrics: Metrics = None) -> Result:
    cfg = cfg or Settings()
    metrics = metrics or Metrics()
    min_len = max(2, round(cfg.min_strip * rate))
    max_gap = round(cfg.max_gap * rate)
    min_unique = max(1, round(cfg.min_unique * rate))
    stride = max(1, round(rate / cfg.seeds_per_second))
    separation = max(1, round(rate))

    with metrics.step("match", "seed search") as step:
        votes = _seed_votes(a, b, stride, separation, cfg)
        for offset, count in _seed_votes(b, a, stride, separation, cfg).items():
            votes[-offset] += count
    offsets = [o for o, count in votes.most_common(cfg.max_offsets) if count >= 2]
    step.note = f"{len(offsets)} offsets to check"

    with metrics.step("match", "verify offsets") as step:
        candidates = _candidates(a, b, offsets, min_len, max_gap, cfg)
    step.note = f"{len(candidates)} candidate runs"
    with metrics.step("match", "select strips") as step:
        strips, covered_a, covered_b = _select(candidates, len(a), len(b), min_len)
    step.note = f"{len(strips)} strips kept"
    return Result(
        strips=strips,
        only_a=_unique(covered_a, a.flat, min_unique),
        only_b=_unique(covered_b, b.flat, min_unique),
    )
