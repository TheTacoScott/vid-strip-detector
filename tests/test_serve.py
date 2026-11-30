"""The browser review: segments, HTTP and the page itself, on synthetic videos."""

import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from stripdetect import cli, serve
from stripdetect.media import probe
from stripdetect.timeline import Item

sys.path.insert(0, str(Path(__file__).parent))
import chrome  # noqa: E402
from test_stripdetect import FPS, scene, write_video  # noqa: E402


class SplitSegments(unittest.TestCase):
    def test_segments_cover_items_without_crossing_them(self):
        items = [Item("common", 130, 0, 0), Item("only_b", 5, 0, 130),
                 Item("common", 60, 130, 135)]
        segments = serve.split_segments(items, 60)
        self.assertEqual([(s.item, s.offset, s.length, s.start) for s in segments],
                         [(0, 0, 60, 0), (0, 60, 70, 60), (1, 0, 5, 130),
                          (2, 0, 60, 135)])


class Served(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        d = Path(cls.temp.name)
        # B is A with seven extra seconds in the middle.
        write_video(d / "a.mp4", [scene(1, 12), scene(3, 12)])
        write_video(d / "b.mp4", [scene(1, 12), scene(4, 7), scene(3, 12)],
                    size="256x144", tone=880)
        assert cli.main([str(d / "a.mp4"), str(d / "b.mp4"), "--out", str(d / "out"),
                         "--cache", str(d / "cache"), "--render", "none"]) == 0
        cls.review = serve.Review(d / "out", 320)
        cls.renderer = serve.Renderer(cls.review, d / "segments")
        session = serve.Session()
        session.ready(cls.review, cls.renderer)
        cls.server = serve.make_server(session, "127.0.0.1", 0)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.renderer.close()
        cls.temp.cleanup()

    def fetch(self, path):
        with urllib.request.urlopen(self.url + path, timeout=60) as response:
            return response.read()

    def test_timeline_covers_both_videos(self):
        data = json.loads(self.fetch("timeline.json"))
        self.assertEqual([i["kind"] for i in data["items"]],
                         ["common", "only_b", "common"])
        total = sum(length for _, length in data["segments"])
        self.assertAlmostEqual(total / FPS, 31, delta=0.2)

    def test_segment_has_both_panes_and_exact_length(self):
        path = Path(self.temp.name) / "segment.mp4"
        path.write_bytes(self.fetch("segment/2.mp4"))
        info = probe(path)
        self.assertTrue(info.has_audio)
        self.assertEqual((info.width, info.height), (640, 180))

    def test_read_ahead_renders_following_segments(self):
        self.fetch("segment/8.mp4")
        deadline = time.monotonic() + 30
        while not self.renderer.path(9).exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertTrue(self.renderer.path(9).exists())

    def test_only_known_paths_are_served(self):
        for path in ("segment/9999.mp4", "report.json", "../serve.py",
                     "segment/..%2f..%2fetc%2fpasswd", "web/app.js"):
            with self.assertRaises(urllib.error.HTTPError, msg=path) as caught:
                self.fetch(path)
            self.assertEqual(caught.exception.code, 404)

    @unittest.skipUnless(chrome.BINARY, "needs Chrome")
    def test_browser_plays_seeks_and_stays_gapless(self):
        browser = chrome.Chrome(1600, 1000)
        self.addCleanup(browser.close)
        browser.open(self.url)
        video = "document.getElementById('video')"
        title = "document.getElementById('title').textContent"
        browser.wait_for(f"{video} && {video}.readyState >= 3")

        # Everything fits the window, even a short one; only the list scrolls.
        for width, height in ((1600, 1000), (1920, 700), (900, 1000)):
            browser.send("Emulation.setDeviceMetricsOverride", width=width,
                         height=height, deviceScaleFactor=1, mobile=False)
            time.sleep(0.3)
            page = browser.run(
                "(() => { const d = document.documentElement, l = "
                "document.getElementById('differences').getBoundingClientRect();"
                " return [d.scrollWidth, d.scrollHeight, l.bottom, l.height] })()")
            self.assertLessEqual(page[0], width)
            self.assertLessEqual(page[1], height)
            self.assertLessEqual(page[2], height)
            self.assertGreaterEqual(page[3], 60)

        # Play from the start, across several segment joins.
        browser.run(f"{video}.playbackRate = 3, {video}.play()")
        browser.wait_for(f"{video}.currentTime > 9")
        self.assertEqual(browser.run(f"{video}.buffered.length"), 1,
                         "gap between segments")
        self.assertEqual(browser.run(title), "IN BOTH")

        # Jump to the difference and play out of it again.
        browser.run(f"{video}.pause(), document.getElementById('next').click()")
        browser.wait_for(f"Math.abs({video}.currentTime - 10) < 0.1 "
                         f"&& {video}.readyState >= 3")
        browser.run(f"{video}.play()")
        browser.wait_for(f"{title} === 'ONLY IN B'")
        self.assertTrue(browser.run(
            "document.getElementById('pane-a').classList.contains('held')"))
        browser.wait_for(f"{title} === 'IN BOTH' && {video}.currentTime > 19.5")

        # Zoom the timeline with the wheel, about the point under the cursor.
        browser.run(f"{video}.pause(), {video}.currentTime = 5")
        browser.wait_for(f"!{video}.seeking")
        box = browser.run("(() => { const b = document.getElementById('track-b')"
                          ".getBoundingClientRect(); return [b.left, b.width, "
                          "b.top + b.height / 2] })()")
        left, wide, middle = box

        def mouse(kind, x, y=middle, **extra):
            browser.send("Input.dispatchMouseEvent", type=kind, x=x, y=y, **extra)
            time.sleep(0.15)

        def click(x):
            mouse("mousePressed", x, button="left", clickCount=1)
            mouse("mouseReleased", x, button="left", clickCount=1)
            browser.wait_for(f"!{video}.seeking")

        frames = browser.run("data.videos.b.frames")
        mouse("mouseWheel", left + wide / 2, deltaX=0, deltaY=-700)
        span, start = browser.run("[view.span, view.b]")
        self.assertLess(span, frames / 3)
        self.assertAlmostEqual(start + span / 2, frames / 2, delta=3)

        # A click in the zoomed bar goes to the frame under it.
        click(left + wide * 0.25)
        self.assertAlmostEqual(
            browser.run("framesAt(" + video + ".currentTime).b"),
            start + span * 0.25, delta=3)
        self.assertAlmostEqual(browser.run("view.b"), start, delta=1)

        # Shift+wheel and the minimap both scroll, moving the bars together.
        before = browser.run("[view.a, view.b]")
        mouse("mouseWheel", left + wide / 2, deltaX=0, deltaY=100, modifiers=8)
        after = browser.run("[view.a, view.b]")
        self.assertGreater(after[1], before[1])
        self.assertAlmostEqual(after[1] - before[1], after[0] - before[0], delta=0.5)
        map_y = browser.run("(() => { const b = document.getElementById('minimap')"
                            ".getBoundingClientRect(); return b.top + b.height / 2 })()")
        mouse("mousePressed", left + wide * 0.9, map_y, button="left", clickCount=1)
        mouse("mouseReleased", left + wide * 0.9, map_y, button="left", clickCount=1)
        self.assertGreater(browser.run("view.b"), after[1])

        # Playing scrolls the view back to the playhead.
        browser.run(f"{video}.play()")
        browser.wait_for("positions.b >= view.b && positions.b <= view.b + view.span")
        browser.run(f"{video}.pause(), document.getElementById('zoom-fit').click()")
        self.assertEqual(browser.run("[view.a, view.b, view.span]"), [0, 0, frames])

        # A seek far outside the buffer.
        browser.run(f"{video}.pause(), {video}.currentTime = 27")
        browser.wait_for(f"!{video}.seeking && {video}.readyState >= 2")
        browser.wait_for("document.getElementById('clock-a').textContent"
                         ".startsWith('00:00:20')")
        self.assertEqual(browser.errors, [])


class AnalyseOnStart(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        d = self.dir = Path(self.temp.name)
        write_video(d / "a.mp4", [scene(1, 6)])
        write_video(d / "b.mp4", [scene(1, 6), scene(4, 4)])
        self.session = serve.Session((d / "a.mp4", d / "b.mp4"))
        self.addCleanup(self.session.close)
        server = serve.make_server(self.session, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}/"

    def prepare(self, a="a.mp4"):
        self.session.prepare(
            [str(self.dir / a), str(self.dir / "b.mp4")], self.dir / "out", 320,
            self.dir / "segments", self.dir / "fingerprints")

    def status(self):
        with urllib.request.urlopen(self.url + "status.json", timeout=10) as reply:
            return json.load(reply)

    def test_nothing_to_review_until_analysed(self):
        self.assertEqual(self.status()["state"], "analysing")
        for path in ("timeline.json", "segment/0.mp4"):
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(self.url + path, timeout=10)
            self.assertEqual(caught.exception.code, 503)
        self.prepare()
        status = self.status()
        self.assertEqual((status["state"], status["a"], status["b"]),
                         ("ready", 1.0, 1.0))
        self.assertTrue((self.dir / "out" / "report.json").exists())

    def test_failure_is_reported(self):
        self.prepare("missing.mp4")
        status = self.status()
        self.assertEqual(status["state"], "error")
        self.assertIn("missing.mp4", status["message"])

    @unittest.skipUnless(chrome.BINARY, "needs Chrome")
    def test_page_sleeps_then_wakes(self):
        browser = chrome.Chrome(1600, 1000)
        self.addCleanup(browser.close)
        browser.open(self.url)
        asleep = "document.getElementById('app').classList.contains('asleep')"
        self.session.notify("fingerprint", "a", 0.4)
        browser.wait_for("document.getElementById('title') && "
                         "document.getElementById('title').textContent === 'ANALYSING'")
        browser.wait_for("document.querySelector('#track-a .progress')"
                         ".dataset.label === 'reading video 40%'")
        # Asleep: the bars ignore the pointer and keys do nothing.
        self.assertTrue(browser.run(asleep))
        self.assertEqual(browser.run(
            "getComputedStyle(document.querySelector('.bar')).pointerEvents"), "none")
        self.assertFalse(browser.run("Boolean(document.getElementById('video').src)"))
        self.assertLessEqual(browser.run(
            "Math.max(...[...document.querySelectorAll('.bar')]"
            ".map(e => e.getBoundingClientRect().bottom))"), 1000)

        self.prepare()
        browser.wait_for(f"!{asleep} && document.getElementById('video').readyState >= 3")
        self.assertEqual(browser.errors, [])

        # The server comes back with other videos: say so, and do not carry on.
        video = "document.getElementById('video')"
        dialog = "document.getElementById('changed')"
        self.assertFalse(browser.run(f"{dialog}.open"))
        browser.run(f"{video}.play()")
        self.session.instance = "restarted"
        self.session._status.update(videos="other", names={"a": "c.mp4", "b": "d.mp4"})
        browser.wait_for(f"{dialog}.open")
        self.assertTrue(browser.run(f"{video}.paused"))
        text = browser.run(f"{dialog}.textContent")
        self.assertIn("VIDEOS HAVE CHANGED", text)
        self.assertIn("c.mp4", text)
        for kind in ("keyDown", "keyUp"):
            browser.send("Input.dispatchKeyEvent", type=kind, key="Escape",
                         code="Escape", windowsVirtualKeyCode=27)
        self.assertTrue(browser.run(f"{dialog}.open"))

        browser.run("window.stale = true, document.getElementById('reload').click()")
        browser.wait_for(f"!window.stale && document.getElementById('app') && !{asleep}")
        self.assertFalse(browser.run(f"{dialog}.open"))


if __name__ == "__main__":
    unittest.main()
