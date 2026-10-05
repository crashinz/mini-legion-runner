from __future__ import annotations

import io
import os
from pathlib import Path
import shutil
import subprocess

from PIL import Image


class DeviceError(RuntimeError):
    pass


def find_adb():
    candidates = [os.environ.get("MINILEGION_ADB", ""), shutil.which("adb")]
    for drive in ("C", "D", "E"):
        for parent in ("LDPlayer", "leidian", "Program Files/LDPlayer"):
            base = Path(f"{drive}:/{parent}")
            if base.exists():
                candidates.extend(str(p) for p in base.glob("*/adb.exe"))
    return next((str(p) for p in candidates if p and Path(p).is_file()), "")


class Adb:
    def __init__(self, executable, serial=""):
        self.executable = str(executable)
        self.serial = serial

    def run(self, *args, timeout=12, device=True):
        command = [self.executable]
        if device:
            if not self.serial:
                raise DeviceError("Choose a connected Android device first.")
            command += ["-s", self.serial]
        command.extend(str(a) for a in args)
        try:
            result = subprocess.run(command, capture_output=True, timeout=timeout,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise DeviceError(f"Android connection failed: {exc}") from exc
        if result.returncode:
            raise DeviceError(result.stderr.decode(errors="replace").strip() or "ADB command failed.")
        return result.stdout

    def devices(self):
        output = self.run("devices", device=False).decode(errors="replace")
        return [line.split()[0] for line in output.splitlines()
                if len(line.split()) == 2 and line.split()[1] == "device"]

    def connect_local(self, port):
        port = int(port)
        if not 1 <= port <= 65535:
            raise DeviceError("Port must be between 1 and 65535.")
        return self.run("connect", f"127.0.0.1:{port}", device=False, timeout=5).decode(errors="replace")

    def screenshot(self):
        raw = self.run("exec-out", "screencap", "-p")
        try:
            result = Image.open(io.BytesIO(raw)).convert("RGB")
            result.load()
            return result
        except Exception as exc:
            raise DeviceError("LDPlayer did not return a valid screenshot.") from exc

    def tap(self, x, y):
        self.run("shell", "input", "tap", round(x), round(y))

    def swipe(self, x1, y1, x2, y2, duration=450):
        self.run("shell", "input", "swipe", round(x1), round(y1), round(x2), round(y2), duration)
