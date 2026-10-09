from __future__ import annotations

import io
import os
from pathlib import Path
import shutil
import subprocess
import struct
import threading
import time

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

    def screenshot_raw(self):
        """Avoid Android PNG compression during time-sensitive warning checks."""
        return decode_screencap(self.run('exec-out','screencap'))

    def start_capture(self, size):
        from .capture import FastCapture
        return FastCapture(self, size)

    def start_combat_capture(self, size):
        from .capture import FastCapture
        return FastCapture(self, size, joystick=True)

    def start_travel_capture(self, size):
        from .capture import FastCapture,COMBAT_MAX_FPS
        return FastCapture(self, size, max_fps=COMBAT_MAX_FPS, joystick=True)

    def tap(self, x, y):
        self.run("shell", "input", "tap", round(x), round(y))

    def swipe(self, x1, y1, x2, y2, duration=450):
        self.run("shell", "input", "swipe", round(x1), round(y1), round(x2), round(y2), duration)


def decode_screencap(raw):
    if len(raw)<12:
        raise DeviceError('Incomplete Android screenshot header.')
    width,height,fmt=struct.unpack_from('<III',raw)
    if not (1<=width<=8192 and 1<=height<=8192) or fmt not in (1,2,3):
        raise DeviceError('Unsupported raw Android screenshot format.')
    channels=3 if fmt==3 else 4
    header=len(raw)-width*height*channels
    if header not in (12,16):
        raise DeviceError('Incomplete raw Android screenshot.')
    return Image.frombytes('RGB' if channels==3 else 'RGBA',(width,height),raw[header:]).convert('RGB')


class LiveCapture:
    """Decode continuously so the runner reads the newest frame, never a queue.

    Screenrecord has a 180 second limit; renew only our own recording process.
    Failed/stalled feeds return None so the runner can fall back to screencap.
    """
    def __init__(self, executable, serial, size):
        if not serial:
            raise DeviceError('Choose a connected Android device first.')
        self.command=[executable,'-s',serial,'exec-out','screenrecord',
                      '--output-format=h264','--bit-rate','6000000',
                      '--time-limit','180','-']
        self.size=size
        self.lock=threading.Lock()
        self.stopped=threading.Event()
        self.frame=None
        self.process=None
        self.error=None
        self.thread=threading.Thread(target=self._decode,daemon=True,name='LDPlayer video')
        self.thread.start()

    def latest(self, after=0., max_age=.4):
        with self.lock:
            frame=self.frame
        if frame is None or frame[1]<=after or time.monotonic()-frame[1]>max_age:
            return None
        return frame

    def _decode(self):
        try:
            import av
            while not self.stopped.is_set():
                process=subprocess.Popen(self.command,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                                         creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                with self.lock:
                    self.process=process
                if self.stopped.is_set():
                    process.terminate()
                codec=av.CodecContext.create('h264','r')
                codec.thread_count=1
                last_conversion=0.
                try:
                    while not self.stopped.is_set() and (chunk:=process.stdout.read1(65536)):
                        received=time.monotonic()
                        newest=None
                        for packet in codec.parse(chunk):
                            for frame in codec.decode(packet): newest=frame
                        if newest is not None and received-last_conversion>=.06:
                            image=newest.to_image().convert('RGB')
                            with self.lock:
                                self.frame=(image,received)
                            last_conversion=received
                    if not self.stopped.is_set() and process.wait(timeout=2)!=0:
                        raise DeviceError('LDPlayer video capture ended unexpectedly.')
                finally:
                    if process.poll() is None: process.terminate()
                    process.wait(timeout=2)
                    process.stdout.close()
                # Do not spin if screenrecord exits immediately without a frame.
                if not last_conversion and not self.stopped.is_set():
                    raise DeviceError('LDPlayer video capture returned no frames.')
        except Exception as exc:
            self.error=str(exc)
        finally:
            with self.lock:
                self.frame=None

    def close(self):
        self.stopped.set()
        with self.lock:
            process=self.process
            self.frame=None
        if process is not None and process.poll() is None:
            try: process.terminate()
            except OSError: pass
        self.thread.join(timeout=3)
