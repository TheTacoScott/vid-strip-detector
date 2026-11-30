"""Drive a headless Chrome over its DevTools pipe, with only the standard library."""

import base64
import json
import os
import select
import shutil
import subprocess
import tempfile
import time

BINARY = shutil.which("google-chrome") or shutil.which("chromium")


class Chrome:
    def __init__(self, width=2560, height=1300):
        self.profile = tempfile.TemporaryDirectory(prefix="chrome-profile-")
        to_chrome, self._write = os.pipe()
        self._read, from_chrome = os.pipe()

        def wire():  # Chrome expects to read commands on fd 3 and answer on fd 4.
            a, b = os.dup(to_chrome), os.dup(from_chrome)
            os.dup2(a, 3)
            os.dup2(b, 4)

        self.process = subprocess.Popen(
            [BINARY, "--headless=new", "--remote-debugging-pipe", "--no-first-run",
             "--disable-gpu", "--mute-audio",
             "--autoplay-policy=no-user-gesture-required",
             f"--window-size={width},{height}",
             f"--user-data-dir={self.profile.name}", "about:blank"],
            preexec_fn=wire, close_fds=False,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.close(to_chrome)
        os.close(from_chrome)
        self._buffer = b""
        self._id = 0
        self.errors = []
        targets = self._call("Target.getTargets")["targetInfos"]
        page = next(t for t in targets if t["type"] == "page")
        self.session = self._call(
            "Target.attachToTarget", targetId=page["targetId"], flatten=True)["sessionId"]
        self.send("Runtime.enable")
        self.send("Page.enable")
        self.send("Emulation.setDeviceMetricsOverride", width=width, height=height,
                  deviceScaleFactor=1, mobile=False)

    def _receive(self, deadline):
        while b"\0" not in self._buffer:
            if not select.select([self._read], [], [], max(0, deadline - time.monotonic()))[0]:
                raise TimeoutError("Chrome did not answer")
            data = os.read(self._read, 1 << 20)
            if not data:
                raise RuntimeError("Chrome exited")
            self._buffer += data
        message, _, self._buffer = self._buffer.partition(b"\0")
        return json.loads(message)

    def _call(self, method, session=None, timeout=60, **params):
        self._id += 1
        message = {"id": self._id, "method": method, "params": params}
        if session:
            message["sessionId"] = session
        os.write(self._write, json.dumps(message).encode() + b"\0")
        deadline = time.monotonic() + timeout
        while True:
            reply = self._receive(deadline)
            if reply.get("method") == "Runtime.exceptionThrown":
                self.errors.append(json.dumps(reply["params"]["exceptionDetails"])[:600])
            elif reply.get("method") == "Runtime.consoleAPICalled" \
                    and reply["params"]["type"] == "error":
                self.errors.append(json.dumps(reply["params"]["args"])[:600])
            if reply.get("id") == message["id"]:
                if "error" in reply:
                    raise RuntimeError(f"{method}: {reply['error']}")
                return reply["result"]

    def send(self, method, **params):
        return self._call(method, self.session, **params)

    def open(self, url):
        self.send("Page.navigate", url=url)

    def run(self, expression, timeout=60):
        """Evaluate JavaScript, awaiting promises, and return its value."""
        result = self._call("Runtime.evaluate", self.session, timeout=timeout,
                            expression=expression, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in result:
            raise RuntimeError(json.dumps(result["exceptionDetails"])[:900])
        return result["result"].get("value")

    def wait_for(self, expression, timeout=30):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.run(f"Boolean({expression})"):
                return
            time.sleep(0.05)
        raise TimeoutError(f"never became true: {expression}")

    def screenshot(self, path):
        data = self.send("Page.captureScreenshot", format="png")["data"]
        with open(path, "wb") as handle:
            handle.write(base64.b64decode(data))

    def close(self):
        try:
            self._call("Browser.close", timeout=10)
            self.process.wait(10)
        except (RuntimeError, TimeoutError, OSError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait()
        os.close(self._read)
        os.close(self._write)
        try:
            self.profile.cleanup()
        except OSError:
            pass
