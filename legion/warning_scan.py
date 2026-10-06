"""Scan the video independently of map registration; never send input here."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
import cv2
import numpy as np

from .avoidance import warning_regions, world_mask
from .vision import normalized
from .navigation import MapView, registration_mask, valid_transform
from .health import CharacterHealth, read_health
from .combat_panel import boss_bar, enemy_bars


class SceneryReference:
    """Track fresh map-matching floor/wall pixels without running SIFT again."""
    def __init__(self, image, view, captured, panel):
        self.captured=captured
        self.background=view.background
        self.walkable=view.walkable
        self.screen_to_map=getattr(view,'screen_to_map',np.float64([[1,0,0],[0,1,0]]))
        self.size=image.size
        self.gray=cv2.resize(cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY),None,fx=.5,fy=.5)
        agreement=np.max(np.abs(np.asarray(image,dtype=np.int16)-view.background.astype(np.int16)),axis=2)<25
        mask=registration_mask(image.size,panel)
        mask[~agreement]=0
        mask=cv2.erode(mask,np.ones((5,5),np.uint8))
        mask=cv2.resize(mask,(self.gray.shape[1],self.gray.shape[0]),interpolation=cv2.INTER_AREA)
        mask=(mask==255).astype(np.uint8)*255
        self.points=cv2.goodFeaturesToTrack(self.gray,250,.03,7,mask=mask)

    def align(self,image,captured,panel):
        self.failure=None
        if not 0<=captured-self.captured<=2.0:
            self.failure='expired-reference';return None
        if self.points is None:
            self.failure='no-scenery-features';return None
        if image.size!=self.size:return None
        gray=cv2.resize(cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY),(self.gray.shape[1],self.gray.shape[0]))
        if gray.shape!=self.gray.shape:return None
        source=self.points.reshape(-1,2)
        points,status,error=cv2.calcOpticalFlowPyrLK(self.gray,gray,source,None,winSize=(21,21),maxLevel=3)
        if points is None:return None
        back,reverse,_=cv2.calcOpticalFlowPyrLK(gray,self.gray,points,None,winSize=(21,21),maxLevel=3)
        if back is None:return None
        good=(status.ravel()>0)&(reverse.ravel()>0)&(error.ravel()<15)&(np.linalg.norm(back-source,axis=1)<.5)
        # Track on a smaller image, but retain the original full-resolution
        # round-trip, feature-spread and transform validation requirements.
        scale=np.array(self.size)/np.array([gray.shape[1],gray.shape[0]])
        points=points*scale;source=source*scale
        xy=np.rint(points).astype(int);w,h=self.size
        inside=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
        good&=inside
        allowed=registration_mask(image.size,panel)
        good[inside]&=allowed[xy[inside,1],xy[inside,0]]>0
        if good.sum()<18 or good.sum()<len(source)*.6:
            self.failure='scenery-track-lost';return None
        matrix,inliers=cv2.estimateAffinePartial2D(points[good],source[good],method=cv2.RANSAC,ransacReprojThreshold=2)
        quality=valid_transform(points[good],source[good],matrix,inliers)
        if quality is None:
            self.failure='camera-fit-rejected';return None
        flags=cv2.WARP_INVERSE_MAP
        world=self.screen_to_map@np.vstack((matrix,[0,0,1]))
        return MapView(world,
                cv2.warpAffine(self.walkable,matrix,image.size,flags=flags|cv2.INTER_NEAREST),
                *quality,cv2.warpAffine(self.background,matrix,image.size,flags=flags|cv2.INTER_LINEAR),
                method='scanner-tracked')


class FlashEvidence:
    def __init__(self, panel):
        self.panel = panel
        self.previous = None
        self.previous_at = None

    def observe(self, image, captured, reference=None):
        aligned=reference.align(image,captured,self.panel) if reference is not None else None
        self.view=aligned
        self.map_aligned=aligned is not None
        background,walkable=(aligned.background,aligned.walkable) if aligned is not None else (None,None)
        mask = warning_regions(image, world_mask(image.size, self.panel), background,walkable,early=True)
        self.raw=mask
        fresh = self.previous_at is not None and .025 <= captured-self.previous_at <= .3
        confirmed = (fresh and self.previous is not None and
                     bool(cv2.bitwise_and(mask, self.previous).any()))
        self.previous, self.previous_at = mask, captured
        return mask if confirmed else None


@dataclass
class ScanFrame:
    native: object
    captured: float
    image: object
    mask: object
    view: object
    warning_at: float | None
    retained: bool = False
    raw: object = None


class WarningMemory:
    """Keep map-space evidence through flicker, never reuse screen coordinates."""
    def __init__(self):self.mask=None;self.matrix=None;self.seen=None;self.onset=None

    def observe(self,mask,view,captured):
        if mask is None:return
        if self.seen is None or captured-self.seen>1.2:self.onset=captured
        self.seen=captured
        # Unregistered observations cannot support camera-corrected retention.
        self.mask=mask.copy() if view is not None else None
        self.matrix=view.screen_to_map.copy() if view is not None else None

    def project(self,view,captured,size):
        if self.mask is None or view is None or not 0<=captured-self.seen<=1.2:return None
        transform=np.linalg.inv(np.vstack((view.screen_to_map,[0,0,1])))@np.vstack((self.matrix,[0,0,1]))
        return cv2.warpAffine(self.mask,transform[:2],size,flags=cv2.INTER_NEAREST)


class FastWarningScanner:
    """Publish fresh registered frames and bounded, camera-corrected flash evidence."""
    def __init__(self, capture, panel, go_at=None):
        self.capture = capture
        self.detector = FlashEvidence(panel)
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.signal = None
        self.latest_sample = None
        self.memory = WarningMemory()
        self.go_at=go_at
        self.combat_at=None
        self.combat_frames=0
        self.last_warning_at=None
        self.timing_events=[]
        self.reference = None
        self.map_frames = 0
        self.map_rejections={}
        self.frames = self.hits = 0
        self.first_at = self.last_at = None
        self.error = None
        self.health = CharacterHealth()
        self.health_readable_frames = 0
        self.thread = threading.Thread(target=self._run, daemon=True, name='Warning scan')
        self.thread.start()

    def set_reference(self,image,view,captured,panel=None,check_panel=False):
        if view is None or view.background is None:return
        if not check_panel:panel=self.detector.panel
        reference=SceneryReference(image,view,captured,panel)
        with self.lock:
            if not check_panel or panel==self.detector.panel:self.reference=reference

    def set_panel(self,panel):
        with self.lock:
            self.detector=FlashEvidence(panel)
            self.reference=None
            self.signal=None
            self.latest_sample=None
            self.memory=WarningMemory()

    def sample(self,after=0.,max_age=.45):
        with self.lock:sample=self.latest_sample
        if sample is None or sample.captured<=after or time.monotonic()-sample.captured>max_age:return None
        return sample

    def evidence(self,view,captured,size):
        with self.lock:
            mask=self.memory.project(view,captured,size)
            return mask,self.memory.onset if mask is not None else None

    def timing(self,enemies,warning,captured):
        self.combat_frames=self.combat_frames+1 if enemies else 0
        if self.combat_at is None and self.combat_frames>=2:
            self.combat_at=captured
            offset=f'{captured-self.go_at:.2f}s after Go' if self.go_at is not None else 'Go time unavailable'
            self.timing_events.append(f'Combat timing: enemy health bars first confirmed ({offset}); this is an observed combat marker, not exact aggro time.')
        if warning:
            if self.last_warning_at is None or captured-self.last_warning_at>3.5:
                offsets=[]
                if self.go_at is not None:offsets.append(f'{captured-self.go_at:.2f}s after Go')
                if self.combat_at is not None:offsets.append(f'{captured-self.combat_at:.2f}s after first enemy bars')
                self.timing_events.append('Warning timing: first confirmed flash '+(', '.join(offsets) or 'without a combat-start marker')+'. Use observed timings to test the 25-second first-cast hypothesis; no timer-triggered movement.')
            self.last_warning_at=captured

    def events(self):
        with self.lock:
            events=self.timing_events+self.health.drain();self.timing_events=[]
            return events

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
                        map_rejections=dict(self.map_rejections),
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
                    with self.lock:detector,reference,memory=self.detector,self.reference,self.memory
                    mask = detector.observe(image, captured, reference)
                    health = read_health(image)
                    enemies=boss_bar(image) or enemy_bars(image)
                    last = captured
                    with self.lock:
                        if detector is not self.detector:continue
                        self.timing(enemies,mask is not None,captured)
                        memory.observe(mask,detector.view,captured)
                        retained=memory.project(detector.view,captured,image.size) if mask is None else None
                        active=mask if mask is not None else retained
                        self.latest_sample=ScanFrame(native,captured,image,active,
                            detector.view,memory.onset if active is not None else None,retained is not None,detector.raw)
                        self.health.observe(health,captured,warning=mask is not None)
                        self.health_readable_frames += int(health is not None)
                        self.frames += 1
                        self.map_frames += int(detector.map_aligned)
                        if not detector.map_aligned:
                            reason=getattr(reference,'failure',None) if reference is not None else 'no-reference'
                            reason=reason or 'unmatched-scene'
                            self.map_rejections[reason]=self.map_rejections.get(reason,0)+1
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
            self.latest_sample = None
            self.health.finish()


class MapTracker:
    """Refresh absolute scenery separately; a warning never waits for SIFT."""
    def __init__(self,capture,navigator,scanner,panel):
        self.capture,self.navigator,self.scanner=capture,navigator,scanner
        self.panel=panel;self.generation=0;self.lock=threading.Lock()
        self.stopped=threading.Event();self.error=None;self.matches=0;self.attempts=0
        self.thread=threading.Thread(target=self._run,daemon=True,name='Map tracking')
        self.thread.start()

    def set_panel(self,panel):
        with self.lock:self.panel=panel;self.generation+=1

    def _run(self):
        last=0.;generation=-1
        try:
            while not self.stopped.is_set():
                started=time.monotonic()
                frame=self.capture.latest(after=last)
                if frame is not None:
                    native,captured=frame;image=normalized(native)
                    with self.lock:panel,current=self.panel,self.generation
                    if current!=generation:self.navigator.reset();generation=current
                    view=self.navigator.locate(image,panel)
                    self.attempts+=1;self.matches+=int(view is not None)
                    with self.lock:
                        if current==self.generation and not self.stopped.is_set():
                            self.scanner.set_reference(image,view,captured,panel,check_panel=True)
                    last=captured
                self.stopped.wait(max(.01,.5-(time.monotonic()-started)))
        except Exception as exc:self.error=str(exc)

    def stats(self):return dict(attempts=self.attempts,matches=self.matches,error=self.error)

    def close(self):self.stopped.set();self.thread.join(timeout=3)
