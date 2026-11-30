"""End-to-end checks on synthetic videos with known cuts.

Run with: python3 -m unittest discover tests
"""

import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np
import yaml
from scipy.ndimage import zoom

from stripdetect import cli, match, render, stats, timeline
from stripdetect.fingerprint import fingerprint_video
from stripdetect.media import MediaError, probe

FPS = 30
WIDTH, HEIGHT = 320, 180


def scene(seed, seconds):
    """Smoothly drifting random blobs: distinct per seed, always changing."""
    rng = np.random.default_rng(seed)
    keys = rng.random((int(seconds * 2) + 2, 6, 10))
    for n in range(round(seconds * FPS)):
        position = n / FPS * 2
        i, t = int(position), position % 1
        grid = keys[i] * (1 - t) + keys[i + 1] * t
        yield (zoom(grid, (HEIGHT / 6, WIDTH / 10), order=1) * 255).astype(np.uint8)


def black(seconds):
    for _ in range(round(seconds * FPS)):
        yield np.zeros((HEIGHT, WIDTH), np.uint8)


def write_video(path, parts, size=f"{WIDTH}x{HEIGHT}", crf=18, tone=440):
    frames = [frame for part in parts for frame in part]
    # A source chapter spanning the file, as many real videos have.
    chapters = Path(f"{path}.txt")
    chapters.write_text(";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1\nSTART=0\n"
                        f"END={len(frames) // FPS}\ntitle=source\n")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{WIDTH}x{HEIGHT}",
         "-r", str(FPS), "-i", "pipe:0",
         "-f", "lavfi", "-i", f"sine=frequency={tone}:duration={len(frames) / FPS}",
         "-i", str(chapters), "-map_chapters", "2",
         "-vf", f"scale={size.replace('x', ':')}",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
         "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)],
        input=b"".join(f.tobytes() for f in frames), check=True)


def gray_frames(path, width, height):
    data = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:V:0",
         "-vf", f"scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "gray",
         "pipe:1"], capture_output=True, check=True).stdout
    return np.frombuffer(data, np.uint8).reshape(-1, height, width).astype(np.int16)


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.temp.name)
        # A: s1 s2 s3          s5          B is smaller and more compressed,
        # B: s1    s3 s4(new)  s5 s2       drops nothing, adds s4, moves s2.
        write_video(cls.dir / "a.mp4",
                    [scene(1, 6), scene(2, 4), scene(3, 5), black(1), scene(5, 6)])
        write_video(cls.dir / "b.mp4",
                    [scene(1, 6), scene(3, 5), scene(4, 3), black(1), scene(5, 6),
                     scene(2, 4)], size="256x144", crf=30, tone=880)
        cls.a, cls.b = probe(cls.dir / "a.mp4"), probe(cls.dir / "b.mp4")
        cls.rate = Fraction(FPS)
        cls.prints = [fingerprint_video(i, cls.rate) for i in (cls.a, cls.b)]
        cls.result = match.find_strips(*cls.prints, FPS)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def assertRanges(self, actual, expected, tolerance=3):
        self.assertEqual(len(actual), len(expected), actual)
        for got, want in zip(actual, expected):
            for g, w in zip(got, want):
                self.assertLessEqual(abs(g - w * FPS), tolerance, actual)

    def test_nothing_only_in_a(self):
        self.assertEqual([s for s in self.result.only_a if not s.blank], [])

    def test_inserted_scene_is_only_in_b(self):
        found = [(s.start, s.end) for s in self.result.only_b if not s.blank]
        self.assertRanges(found, [(11, 14)])

    def test_common_strips_including_moved_one(self):
        found = [(s.a_start, s.a_end, s.b_start) for s in self.result.strips]
        self.assertRanges(found, [
            (0, 6, 0), (6, 10, 21), (10, 15, 6), (15, 22, 14)])

    def test_swapping_inputs_swaps_unique_side(self):
        swapped = match.find_strips(*self.prints[::-1], FPS)
        found = [(s.start, s.end) for s in swapped.only_a if not s.blank]
        self.assertRanges(found, [(11, 14)])

    def test_walk_plays_every_frame_once(self):
        n_a, n_b = (len(p) for p in self.prints)
        walk = timeline.build_timeline(self.result, n_a, n_b, FPS // 2)
        for side, other, total in (("a", "only_b", n_a), ("b", "only_a", n_b)):
            seen = np.zeros(total, int)
            for item in walk:
                if item.kind != other:
                    start = getattr(item, f"{side}_start")
                    seen[start:start + item.length] += 1
            self.assertLessEqual((seen != 1).sum(), 4, side)
        self.assertIn("MOVED", [item.note for item in walk])

    def test_render_length_and_streams(self):
        n_a, n_b = (len(p) for p in self.prints)
        walk = timeline.build_timeline(self.result, n_a, n_b, FPS // 2)
        project = render.Project(self.a, self.b, self.rate, n_a, n_b, self.result,
                                 pane_width=640)
        tracks = [render.extract_audio(i, self.dir / f"{k}.raw")
                  for k, i in enumerate((self.a, self.b))]
        output = self.dir / "diff.mp4"
        render.render(project, walk, output, tracks, self.dir / "work")
        info = probe(output)
        self.assertTrue(info.has_audio)
        self.assertEqual((info.width, info.height), project.size)
        expected = sum(item.length for item in walk) / FPS
        self.assertAlmostEqual(info.duration, expected, delta=0.05)

        # Mid way through each item, every playing pane shows the right frame.
        pane_w, pane_h = project.pane_width, project.pane_height
        rendered = gray_frames(output, *project.size)
        sources = [gray_frames(i.path, pane_w, pane_h) for i in (self.a, self.b)]
        top, begin = project.pane_top, 0
        for item in walk:
            middle = item.length // 2
            for side, (name, kind) in enumerate((("a", "only_b"), ("b", "only_a"))):
                if item.kind == kind or item.note == "BLANK":
                    continue
                pane = rendered[begin + middle,
                                top + 10:top + pane_h - 10,
                                side * pane_w + 10:(side + 1) * pane_w - 10]
                start = getattr(item, f"{name}_start") + middle
                errors = [np.abs(pane - sources[side][n, 10:-10, 10:-10]).mean()
                          for n in range(start - 6, start + 7)]
                self.assertLessEqual(abs(int(np.argmin(errors)) - 6), 1, item)
                self.assertLess(min(errors), 8, item)
            begin += item.length

    def test_cli(self):
        out = self.dir / "out"
        code = cli.main([str(self.dir / "a.mp4"), str(self.dir / "b.mp4"),
                         "--out", str(out), "--cache", str(self.dir / "cache"),
                         "--render", "unique"])
        self.assertEqual(code, 0)
        for name in ("report.txt", "report.json", "overview.png", "unique.mp4",
                     "timings.txt", "stats.yaml"):
            self.assertTrue((out / name).exists(), name)

        data = yaml.safe_load((out / "stats.yaml").read_text(encoding="utf-8"))
        self.assertEqual(data["results"]["common_strips"], 4)
        self.assertAlmostEqual(data["results"]["b"]["unique_seconds"], 3, delta=0.2)
        self.assertEqual(data["results"]["a"]["unique_strips"], 0)
        self.assertIn("unique.mp4", data["outputs"])
        self.assertEqual(data["timings_seconds"]["name"], "total")


class Yaml(unittest.TestCase):
    def test_nested_values_round_trip(self):
        value = {"a": [{"name": "x: [y] #z", "n": 1, "steps": [{"w": 0.5}]}, "s"],
                 "empty": {}, "none": None, "flag": True, "list": []}
        self.assertEqual(yaml.safe_load(stats.to_yaml(value)), value)


class Retries(unittest.TestCase):
    def test_failing_command_is_retried_then_reported(self):
        with mock.patch.object(render.time, "sleep") as sleep:
            with self.assertRaises(MediaError):
                render._run(["ffmpeg", "-v", "error", "-i", "/nonexistent",
                             "-f", "null", "-"], attempts=3)
        self.assertEqual(sleep.call_count, 2)


if __name__ == "__main__":
    unittest.main()
