"""Scan the video independently of map registration; never send input here."""
from __future__ import annotations

import threading
import time
import cv2
import numpy as np

from .avoidance import warning_regions, world_mask
from .vision import normalized
from .navigation import registration_mask, valid_transform
from .health import CharacterHealth, read_health


class SceneryReference:
    """Track fresh map-matching floor/wall pixels without running SIFT again."""
    def __init__(self, image, view, captured, panel):
        self.captured=captured
        self.background=view.background
        self.walkable=view.walkable
        self.gray=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY)
        agreement=np.max(np.abs(np.asarray(image,dtype=np.int16)-view.background.astype(np.int16)),axis=2)<25
        mask=registration_mask(image.size,panel)
        mask[~agreement]=0
        mask=cv2.erode(mask,np.ones((5,5),np.uint8))
        self.points=cv2.goodFeaturesToTrack(self.gray,250,.03,14,mask=mask)

    def align(self,image,captured,panel):
        if not 0<=captured-self.captured<=1.25 or self.points is None:return None
        gray=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY)
        if gray.shape!=self.gray.shape:return None
        source=self.points.reshape(-1,2)
        points,status,error=cv2.calcOpticalFlowPyrLK(self.gray,gray,source,None,winSize=(21,21),maxLevel=3)
        if points is None:return None
        back,reverse,_=cv2.calcOpticalFlowPyrLK(gray,self.gray,points,None,winSize=(21,21),maxLevel=3)
        if back is None:return None
        good=(status.ravel()>0)&(reverse.ravel()>0)&(error.ravel()<15)&(np.linalg.norm(back-source,axis=1)<1)
        xy=np.rint(points).astype(int);h,w=gray.shape
        inside=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        good&=inside
        allowed=registration_mask(image.size,panel)
        good[inside]&=allowed[xy[inside,1],xy[inside,0]]>0
        if good.sum()<18 or good.sum()<len(source)*.6:return None
        matrix,inliers=cv2.estimateAffinePartial2D(points[good],source[good],method=cv2.RANSAC,ransacReprojThreshold=2)
        if valid_transform(points[good],source[good],matrix,inliers) is None:return None
        flags=cv2.WARP_INVERSE_MAP
        return (cv2.warpAffine(self.background,matrix,image.size,flags=flags|cv2.INTER_LINEAR),
                cv2.warpAffine(self.walkable,matrix,image.size,flags=flags|cv2.INTER_NEAREST))


class FlashEvidence:
    def __init__(self, panel):
        self.panel = panel
        self.previous = None
        self.previous_at = None

    def observe(self, image, captured, reference=None):
        aligned=reference.align(image,captured,self.panel) if reference is not None else None
        self.map_aligned=aligned is not None
        background,walkable=aligned if aligned is not None else (None,None)
        mask = warning_regions(image, world_mask(image.size, self.panel), background,walkable,early=True)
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
        self.reference = None
        self.map_frames = 0
        self.frames = self.hits = 0
        self.first_at = self.last_at = None
        self.error = None
        self.health = CharacterHealth()
        self.health_readable_frames = 0
        self.thread = threading.Thread(target=self._run, daemon=True, name='Warning scan')
        self.thread.start()

    def set_reference(self,image,view,captured):
        reference=SceneryReference(image,view,captured,self.detector.panel) if view is not None and view.background is not None else None
        with self.lock:self.reference=reference

    def set_panel(self,panel):
        with self.lock:
            self.detector=FlashEvidence(panel)
            self.reference=None
            self.signal=None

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
                        map_frames=self.map_frames,
                        health_readable_frames=self.health_readable_frames,
                        checks_per_second=round((self.frames-1)/elapsed, 1) if elapsed else 0,
                        error=self.error)

    def health_events(self):
        with self.lock:return self.health.drain()

    def _run(self):
        last = 0.
        try:
            while not self.stopped.is_set():
                started = time.monotonic()
                frame = self.capture.latest(after=last)
                if frame is not None:
                    native, captured = frame
                    image = normalized(native)
                    with self.lock:detector,reference=self.detector,self.reference
                    mask = detector.observe(image, captured, reference)
                    health = read_health(image)
                    last = captured
                    with self.lock:
                        self.health.observe(health,captured,warning=mask is not None)
                        self.health_readable_frames += int(health is not None)
                        self.frames += 1
                        self.map_frames += int(detector.map_aligned)
                        if self.first_at is None: self.first_at = captured
                        self.last_at = captured
                        if mask is not None and detector is self.detector:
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
            self.health.finish()
