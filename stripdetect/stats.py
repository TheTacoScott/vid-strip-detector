"""stats.yaml: one machine and human readable record of a run."""

import json
from pathlib import Path


def to_yaml(value, indent=0) -> str:
    """Emit dicts, lists and scalars as block style YAML.

    Strings are written as JSON strings, which YAML reads unchanged, so no
    quoting rules (or extra dependency) are needed.
    """
    pad = "  " * indent
    if isinstance(value, dict) and value:
        lines = []
        for key, item in value.items():
            if isinstance(item, (dict, list)) and item:
                lines.append(f"{pad}{key}:\n{to_yaml(item, indent + 1)}")
            else:
                lines.append(f"{pad}{key}: {to_yaml(item).strip()}\n")
        return "".join(lines)
    if isinstance(value, list) and value:
        # Each entry is emitted one level deeper, then its first indent is
        # swapped for the list marker.
        return "".join(
            f"{pad}- {to_yaml(item, indent + 1)[len(pad) + 2:]}"
            if isinstance(item, dict) and item
            else f"{pad}- {to_yaml(item).strip()}\n"
            for item in value)
    return json.dumps(value, ensure_ascii=False) + "\n"


def _video(info, frames, rate):
    return {
        "path": info.path,
        "size_bytes": Path(info.path).stat().st_size,
        "duration_seconds": round(info.duration, 3),
        "width": info.width,
        "height": info.height,
        "fps": round(float(info.fps), 3),
        "has_audio": info.has_audio,
        "frames_analysed": frames,
        "analysed_seconds": round(frames / float(rate), 3),
    }


def _side(spans, strips, side, frames, rate):
    """How much of one video is shared, unique, or neither."""
    shared = [False] * frames
    for strip in strips:
        start = getattr(strip, f"{side}_start")
        shared[start:start + strip.length] = [True] * len(shared[start:start + strip.length])
    unique = [s for s in spans if not s.blank]

    def seconds(count):
        return round(count / float(rate), 3)

    return {
        "shared_seconds": seconds(sum(shared)),
        "shared_percent": round(100 * sum(shared) / max(frames, 1), 2),
        "unique_strips": len(unique),
        "unique_seconds": seconds(sum(s.end - s.start for s in unique)),
        "blank_unmatched_strips": len(spans) - len(unique),
    }


def collect(a, b, n_a, n_b, rate, result, settings, outputs, metrics) -> dict:
    scores = [(s.score, s.length) for s in result.strips]
    weight = sum(length for _, length in scores)
    return {
        "inputs": {"a": _video(a, n_a, rate), "b": _video(b, n_b, rate)},
        "analysis_fps": str(rate),
        "results": {
            "common_strips": len(result.strips),
            "average_similarity": round(
                sum(s * n for s, n in scores) / weight, 4) if weight else None,
            "a": _side(result.only_a, result.strips, "a", n_a, rate),
            "b": _side(result.only_b, result.strips, "b", n_b, rate),
        },
        "settings": settings,
        "outputs": {p.name: {"size_bytes": p.stat().st_size} for p in outputs},
        "timings_seconds": metrics.root.as_dict(),
    }
