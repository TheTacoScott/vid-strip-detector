"""Where the time goes: nested wall and CPU timings, reported after a run."""

import os
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager


def run_measured(command, **popen):
    """Run a command; return (exit code, stderr text, CPU seconds it used)."""
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stderr=errors, **popen)
        try:
            cpu = wait_measured(process)
        except BaseException:
            process.kill()
            raise
        errors.seek(0)
        return process.returncode, errors.read().decode(errors="replace"), cpu


def wait_measured(process) -> float:
    """Wait for a Popen child and return the CPU seconds it used."""
    _, status, usage = os.wait4(process.pid, 0)
    process.returncode = os.waitstatus_to_exitcode(status)
    return usage.ru_utime + usage.ru_stime


class Step:
    def __init__(self, name):
        self.name = name
        self.wall = None
        self.cpu = None      # CPU seconds
        self.media = None    # seconds of video handled, for a realtime factor
        self.note = ""
        self.children = {}

    def as_dict(self):
        out = {"name": self.name}
        for key in ("wall", "cpu", "media"):
            if getattr(self, key) is not None:
                out[key] = round(getattr(self, key), 3)
        if self.note:
            out["note"] = self.note
        if self.children:
            out["steps"] = [c.as_dict() for c in self.children.values()]
        return out


class Metrics:
    def __init__(self):
        self.started = time.monotonic()
        self._cpu_started = self._process_cpu()
        self.root = Step("total")
        self._lock = threading.Lock()

    @staticmethod
    def _process_cpu():
        """CPU seconds used so far by this process and its finished children."""
        t = os.times()
        return t.user + t.system + t.children_user + t.children_system

    def get(self, *path) -> Step:
        """The step at this path, created (in report order) if it is new."""
        with self._lock:
            node = self.root
            for name in path:
                node = node.children.setdefault(name, Step(name))
            return node

    @contextmanager
    def step(self, *path):
        node = self.get(*path)
        start = time.monotonic()
        try:
            yield node
        finally:
            node.wall = (node.wall or 0) + time.monotonic() - start

    def finish(self):
        self.root.wall = time.monotonic() - self.started
        self.root.cpu = self._process_cpu() - self._cpu_started

    def report(self) -> str:
        total = self.root.wall or 1e-9
        lines = [
            "TIMINGS",
            "  Indented steps may run in parallel, so they can add up to more than",
            "  the step above them. CPU is processor time; x real is video seconds",
            "  handled per second of wall time.",
            "",
            f"  {'step':40} {'wall':>8} {'% total':>8} {'CPU':>9} {'x real':>7}",
        ]

        def walk(node, depth):
            name = "  " * depth + node.name
            wall = "" if node.wall is None else f"{node.wall:7.1f}s"
            share = "" if node.wall is None else f"{100 * node.wall / total:6.1f}%"
            cpu = "" if node.cpu is None else f"{node.cpu:8.1f}s"
            speed = ""
            if node.media is not None and node.wall:
                speed = f"{node.media / node.wall:6.1f}x"
            line = f"  {name:40} {wall:>8} {share:>8} {cpu:>9} {speed:>7}"
            if node.note:
                line += f"  {node.note}"
            lines.append(line.rstrip())
            for child in node.children.values():
                walk(child, depth + 1)

        for child in self.root.children.values():
            walk(child, 0)
        total_step = Step("total")
        total_step.wall, total_step.cpu = self.root.wall, self.root.cpu
        walk(total_step, 0)
        cores = os.cpu_count() or 1
        busy = 100 * (self.root.cpu or 0) / (total * cores)
        lines.append(f"  average load: {busy:.0f}% of {cores} cores")
        return "\n".join(lines) + "\n"
