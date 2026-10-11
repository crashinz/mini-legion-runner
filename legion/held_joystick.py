"""Renewable joystick contact, with an independent stop/freshness watchdog."""
import threading
import time
import math


class HeldJoystick:
    def __init__(self, capture, control, *, clock=time.monotonic, start_worker=True):
        self.capture, self.control, self.clock = capture, control, clock
        self.lock = threading.RLock()
        self.closed = threading.Event()
        self.point = None
        self.origin = None
        self.deadline = 0.
        self.route_captured = None
        self.route_deadline = None
        self.started = None
        self.accounted = None
        self.seconds = {}
        self.purpose = None
        self.error = None
        self.thread = None
        if start_worker:
            self.thread = threading.Thread(target=self._watch, daemon=True, name='Joystick release watchdog')
            self.thread.start()

    @property
    def active(self):
        with self.lock:return self.point is not None

    def blocked(self):
        return (self.closed.is_set() or self.control.stop.is_set() or self.control.paused.is_set() or
                self.capture.stopped.is_set() or
                bool(getattr(getattr(self.control,'session',None),'immediate_due',False)))

    def steer(self, start, end, captured, purpose='fight', expected_origin=None, *, max_hold_seconds=None):
        with self.lock:
            now = self.clock()
            self.tick()
            if self.blocked():return False
            # A caller using the known base may only renew that exact contact.
            # If the watchdog released it while planning, require fresh control
            # recognition on the next frame before sending another down.
            if expected_origin is not None and (self.origin is None or
                    any(abs(a-b)>1e-6 for a,b in zip(self.origin,expected_origin))):return False
            if now-captured > .4:return False
            deadline = min(now+.65, captured+.85)
            route_captured, route_deadline = self.route_captured, self.route_deadline
            if max_hold_seconds is not None:
                if not math.isfinite(max_hold_seconds) or max_hold_seconds<=0:
                    self.release();return False
                limit = now+max_hold_seconds
                # One observation grants one contact budget. Only genuinely
                # newer route pixels may extend it; an older/repeated source
                # can still shorten the current allowance.
                if route_captured is not None and captured<=route_captured:
                    limit = min(limit, route_deadline)
                route_captured = max(captured,route_captured) if route_captured is not None else captured
                route_deadline = limit
                deadline = min(deadline, limit)
                if deadline<=now:
                    self.release();return False
            self._account()
            self.purpose = purpose
            # A fresh route renews the same contact, never another down/up nudge.
            try:
                if self.point is None:
                    self.point = start
                    self.origin = start
                    self.started = self.accounted = now
                    self.capture.joystick_touch(0, *start)
                self.capture.joystick_touch(2, *end)
            except Exception:
                self.release()
                raise
            self.point = end
            self.deadline = deadline
            self.route_captured, self.route_deadline = route_captured, route_deadline
            return True

    def _account(self):
        if self.accounted is not None:
            now = self.clock()
            self.seconds[self.purpose] = self.seconds.get(self.purpose,0.)+max(0., now-self.accounted)
            self.accounted = now

    def take_seconds(self, purpose='fight'):
        with self.lock:
            self._account()
            return self.seconds.pop(purpose,0.)

    def release(self):
        with self.lock:
            if self.point is None:return
            self._account()
            point, self.point = self.point, None
            self.origin = None
            self.started = self.accounted = None
            self.route_captured = self.route_deadline = None
            try:self.capture.joystick_touch(1, *point)
            except Exception as exc:self.error = str(exc)

    def tick(self):
        with self.lock:
            if self.blocked() or self.clock() >= self.deadline:
                self.release()

    def _watch(self):
        while not self.closed.wait(.025):self.tick()

    def close(self):
        self.closed.set()
        self.release()
        if self.thread is not None:self.thread.join(timeout=1)
