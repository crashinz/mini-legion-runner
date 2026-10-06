"""Scan the video independently of map registration; never send input here."""
from __future__ import annotations

import threading
import time
import cv2

from .avoidance import warning_regions, world_mask
from .vision import normalized


class FlashEvidence:
    def __init__(self, panel):
        self.panel = panel
        self.previous = None
        self.previous_at = None

    def observe(self, image, captured):
        mask = warning_regions(image, world_mask(image.size, self.panel), early=True)
        fresh = self.previous_at is not None and .025 <= captured-self.previous_at <= .3
        confirmed = (fresh and self.previous is not None and
                     bool(cv2.bitwise_and(mask, self.previous).any()))
        self.previous, self.previous_at = mask, captured
        return mask if confirmed else None


class FastWarningScanner:
    """Keep the most recent confirmed flash for at most 350 ms.

    The planner receives the *same frame* as the evidence, then registers that
    frame against the map and applies its normal freshness and input checks.
    A mask is never copied onto a different camera position.
    """
    def __init__(self, capture, panel):
        self.capture = capture
        self.detector = FlashEvidence(panel)
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.signal = None
        self.frames = self.hits = 0
        self.first_at = self.last_at = None
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True, name='Warning scan')
        self.thread.start()

    def warning(self, after=0., max_age=.35):
        with self.lock:
            signal = self.signal
        if signal is None or signal[1] <= after or time.monotonic()-signal[1] > max_age:
            return None
        return signal

    def stats(self):
        with self.lock:
            elapsed = (self.last_at-self.first_at) if self.frames > 1 else 0
            return dict(frames=self.frames, confirmed_frames=self.hits,
                        checks_per_second=round((self.frames-1)/elapsed, 1) if elapsed else 0,
                        error=self.error)

    def _run(self):
        last = 0.
        try:
            while not self.stopped.is_set():
                started = time.monotonic()
                frame = self.capture.latest(after=last)
                if frame is not None:
                    native, captured = frame
                    image = normalized(native)
                    mask = self.detector.observe(image, captured)
                    last = captured
                    with self.lock:
                        self.frames += 1
                        if self.first_at is None: self.first_at = captured
                        self.last_at = captured
                        if mask is not None:
                            self.hits += 1
                            self.signal = (native, captured, image, mask)
                self.stopped.wait(max(.005, .05-(time.monotonic()-started)))
        except Exception as exc:
            with self.lock:
                self.error = str(exc)

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=2)
        with self.lock:
            self.signal = None
