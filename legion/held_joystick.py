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
        self.contact_counts = dict(down=0, move=0, up=0, directional_move=0, centred_move=0)
        self.rejections = {}
        self.last_rejection = None
        self.last_release = None
        self.deadline_kind = None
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

    def steer(self, start, end, captured, purpose='fight', expected_origin=None, *, max_hold_seconds=None, not_after=None):
        with self.lock:
            now = self.clock()
            self.tick()
            if self.blocked():return self._reject('control-blocked',captured,now)
            # A caller using the known base may only renew that exact contact.
            # If the watchdog released it while planning, require fresh control
            # recognition on the next frame before sending another down.
            if expected_origin is not None and (self.origin is None or
                    any(abs(a-b)>1e-6 for a,b in zip(self.origin,expected_origin))):
                return self._reject('contact-expired-or-changed',captured,now)
            if now-captured > .4:return self._reject('source-too-old',captured,now)
            deadline = min(now+.65, captured+.85)
            deadline_kind = 'source-age' if captured+.85<=now+.65 else 'renewal'
            route_captured, route_deadline = self.route_captured, self.route_deadline
            if max_hold_seconds is not None:
                if not math.isfinite(max_hold_seconds) or max_hold_seconds<=0:
                    self.release('invalid-route-budget')
                    return self._reject('invalid-route-budget',captured,now)
                limit = now+max_hold_seconds
                # One observation grants one contact budget. Only genuinely
                # newer route pixels may extend it; an older/repeated source
                # can still shorten the current allowance.
                if route_captured is not None and captured<=route_captured:
                    limit = min(limit, route_deadline)
                route_captured = max(captured,route_captured) if route_captured is not None else captured
                route_deadline = limit
                if limit<=deadline:deadline_kind='route-budget'
                deadline = min(deadline, limit)
                if deadline<=now:
                    self.release('route-budget-expired')
                    return self._reject('route-budget-expired',captured,now)
            if not_after is not None:
                if not math.isfinite(not_after):
                    self.release('invalid-absolute-deadline')
                    return self._reject('invalid-absolute-deadline',captured,now)
                # Waiting for this lock or processing the caller's plan must
                # not turn an absolute gathering limit into a fresh duration.
                if not_after<=deadline:deadline_kind='absolute-deadline'
                deadline=min(deadline,not_after)
                if deadline<=now:
                    self.release('absolute-deadline-expired')
                    return self._reject('absolute-deadline-expired',captured,now)
            self._account()
            self.purpose = purpose
            # A fresh route renews the same contact, never another down/up nudge.
            try:
                if self.point is None:
                    self.point = start
                    self.origin = start
                    self.started = self.accounted = now
                    self.capture.joystick_touch(0, *start)
                    self.contact_counts['down']+=1
                self.capture.joystick_touch(2, *end)
                self.contact_counts['move']+=1
                centred=all(abs(a-b)<=1e-6 for a,b in zip(self.origin,end))
                self.contact_counts['centred_move' if centred else 'directional_move']+=1
            except Exception:
                self.release('input-error')
                raise
            self.point = end
            self.deadline = deadline
            self.deadline_kind = deadline_kind
            self.route_captured, self.route_deadline = route_captured, route_deadline
            return True

    def _reject(self,reason,captured,now):
        self.rejections[reason]=self.rejections.get(reason,0)+1
        self.last_rejection=dict(reason=reason,at=now,captured=captured,source_age=now-captured)
        return False

    def snapshot(self):
        """Cheap scalar contact evidence; a MOVE count is not a new drag."""
        with self.lock:
            return dict(active=self.point is not None,purpose=self.purpose,
                origin=self.origin,point=self.point,started=self.started,
                deadline=self.deadline,deadline_kind=self.deadline_kind,
                route_captured=self.route_captured,route_deadline=self.route_deadline,
                contacts=dict(self.contact_counts),rejections=dict(self.rejections),
                last_rejection=dict(self.last_rejection) if self.last_rejection else None,
                last_release=dict(self.last_release) if self.last_release else None)

    def _account(self):
        if self.accounted is not None:
            now = self.clock()
            self.seconds[self.purpose] = self.seconds.get(self.purpose,0.)+max(0., now-self.accounted)
            self.accounted = now

    def take_seconds(self, purpose='fight'):
        with self.lock:
            self._account()
            return self.seconds.pop(purpose,0.)

    def release(self,reason='requested'):
        with self.lock:
            if self.point is None:return
            self._account()
            release=dict(reason=reason,at=self.clock(),purpose=self.purpose,
                started=self.started,deadline=self.deadline,deadline_kind=self.deadline_kind,
                route_captured=self.route_captured,route_deadline=self.route_deadline,up_sent=False)
            point, self.point = self.point, None
            self.origin = None
            self.started = self.accounted = None
            self.route_captured = self.route_deadline = None
            try:
                self.capture.joystick_touch(1, *point)
                self.contact_counts['up']+=1
                release['up_sent']=True
            except Exception as exc:self.error = str(exc)
            self.last_release=release

    def tick(self):
        with self.lock:
            if self.blocked():
                reason=('closed' if self.closed.is_set() else 'stop' if self.control.stop.is_set()
                        else 'pause' if self.control.paused.is_set() else 'capture-stopped'
                        if self.capture.stopped.is_set() else 'session-due')
                self.release(reason)
            elif self.clock() >= self.deadline:
                self.release('watchdog-'+str(self.deadline_kind))

    def _watch(self):
        while not self.closed.wait(.025):self.tick()

    def close(self):
        self.closed.set()
        self.release('closed')
        if self.thread is not None:self.thread.join(timeout=1)
