"""Scan the video independently of map registration; never send input here."""
from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import cv2
import numpy as np

from .avoidance import warning_regions, world_mask, colour_distance
from .vision import normalized
from .navigation import MapView, registration_mask, valid_transform
from .health import CharacterHealth, read_health
from .combat_panel import boss_bar


def valid_local_translation(source, target, matrix, inliers):
    """Recover a short scenery track after actors cover some original points.

    This is only for an already registered reference, never absolute map
    discovery. Fewer survivors require a much tighter, nearly translating fit.
    """
    if matrix is None or inliers is None or not np.isfinite(matrix).all():return None
    selected=inliers.ravel().astype(bool)
    count=int(selected.sum())
    if count<12 or count<len(source)*.85:return None
    scale=float(np.linalg.norm(matrix[:,0]))
    angle=float(np.degrees(np.arctan2(matrix[1,0],matrix[0,0])))
    if not .995<=scale<=1.005 or abs(angle)>.15:return None
    points=source[selected]
    if (np.ptp(points,axis=0)<[130,150]).any():return None
    errors=np.linalg.norm(points@matrix[:,:2].T+matrix[:,2]-target[selected],axis=1)
    if not np.isfinite(errors).all() or np.median(errors)>.75 or np.percentile(errors,95)>1.5:return None
    return count,float(np.median(errors))


class SceneryReference:
    """Track fresh map-matching floor/wall pixels without running SIFT again."""
    def __init__(self, image, view, captured, panel):
        self.captured=captured
        self.background=view.background
        self.walkable=view.walkable
        self.screen_to_map=getattr(view,'screen_to_map',np.float64([[1,0,0],[0,1,0]]))
        self.base_background=self.background
        self.base_walkable=self.walkable
        self.base_screen_to_map=self.screen_to_map.copy()
        self.size=image.size
        small_size=(round(image.width*.5),round(image.height*.5))
        self.gray=cv2.resize(cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY),small_size,interpolation=cv2.INTER_AREA)
        agreement=colour_distance(np.asarray(image),view.background)<25
        mask=registration_mask(image.size,panel)
        mask[~agreement]=0
        mask=cv2.erode(mask,np.ones((5,5),np.uint8))
        mask=cv2.resize(mask,(self.gray.shape[1],self.gray.shape[0]),interpolation=cv2.INTER_AREA)
        mask=(mask==255).astype(np.uint8)*255
        self.points=cv2.goodFeaturesToTrack(self.gray,250,.03,7,mask=mask)
        # Absolute map matches are also scenery evidence, even when lighting
        # makes the strict colour-agreement seed mask sparse (ship decks).
        matched=getattr(view,'scenery_points',None)
        if matched is not None:
            points=[] if self.points is None else list(self.points.reshape(-1,2))
            for point in np.asarray(matched).reshape(-1,2)*np.array(small_size)/np.array(image.size):
                if not points or np.linalg.norm(np.asarray(points)-point,axis=1).min()>=3:
                    points.append(point)
            if points:self.points=np.float32(points[:350]).reshape(-1,1,2)

    def usable(self,minimum=18):
        if self.points is None or len(self.points)<minimum:return False
        spread=np.ptp(self.points.reshape(-1,2),axis=0)*2
        return bool(spread[0]>=130 and spread[1]>=150)

    def following(self,view,captured):
        """Advance verified survivors without searching for new features again."""
        new=object.__new__(SceneryReference)
        new.captured=captured;new.background=view.background;new.walkable=view.walkable
        new.screen_to_map=view.screen_to_map;new.size=self.size
        new.base_background=self.base_background
        new.base_walkable=self.base_walkable
        new.base_screen_to_map=self.base_screen_to_map
        new.gray=self.aligned_gray
        scale=np.array([new.gray.shape[1],new.gray.shape[0]])/np.array(new.size)
        new.points=np.float32(view.scenery_points*scale).reshape(-1,1,2)
        return new

    def align(self,image,captured,panel,prepared=None):
        self.failure=None
        age=captured-self.captured
        if not 0<=age<=2.0:
            self.failure='expired-reference';return None
        if self.points is None:
            self.failure='no-scenery-features';return None
        if image.size!=self.size:return None
        gray=(prepared[0] if prepared is not None else
              cv2.resize(cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY),(self.gray.shape[1],self.gray.shape[0]),interpolation=cv2.INTER_AREA))
        if gray.shape!=self.gray.shape:return None
        self.aligned_gray=gray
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
        allowed=prepared[1] if prepared is not None else registration_mask(image.size,panel)
        good[inside]&=allowed[xy[inside,1],xy[inside,0]]>0
        usual_support=good.sum()>=18 and good.sum()>=len(source)*.6
        # Occlusion is not disagreement: on the ship deck the surviving points
        # can agree precisely even after most original points are covered.
        short_track=0<=age<=.35
        if not usual_support and (not short_track or good.sum()<12):
            self.failure='scenery-track-lost';return None
        matrix,inliers=cv2.estimateAffinePartial2D(points[good],source[good],method=cv2.RANSAC,ransacReprojThreshold=2)
        quality=(valid_transform(points[good],source[good],matrix,inliers) if usual_support else
                 valid_local_translation(points[good],source[good],matrix,inliers))
        if quality is None:
            self.failure='camera-fit-rejected';return None
        # A translating camera does not change zoom. Prefer a robust translation
        # when the surviving scenery agrees: tiny affine-fit scale errors would
        # otherwise accumulate every time a fresh frame becomes the next seed.
        selected=inliers.ravel().astype(bool)
        delta=source[good][selected]-points[good][selected]
        offset=np.median(delta,axis=0)
        residual=np.linalg.norm(delta-offset,axis=1)
        if np.median(residual)<=.75 and np.percentile(residual,95)<=1.5:
            matrix=np.float64([[1,0,offset[0]],[0,1,offset[1]]])
        flags=cv2.WARP_INVERSE_MAP
        world=self.screen_to_map@np.vstack((matrix,[0,0,1]))
        # Sample the original registered scenery once. Warping the preceding
        # warped image on every optical-flow step progressively blurs thin
        # warning rims and moves nearest-neighbour collision boundaries.
        from_base=cv2.invertAffineTransform(self.base_screen_to_map)@np.vstack((world,[0,0,1]))
        return MapView(world,
                cv2.warpAffine(self.base_walkable,from_base,image.size,flags=flags|cv2.INTER_NEAREST),
                *quality,cv2.warpAffine(self.base_background,from_base,image.size,flags=flags|cv2.INTER_LINEAR),
                method='scanner-tracked',scenery_points=points[good][inliers.ravel().astype(bool)])


class SceneryReferences:
    """An occluded new seed must not erase still-fresh visible scenery.

    Every candidate independently passes the same optical-flow and transform
    checks. No pose is reused without matching this frame; all expire at 2s.
    """
    def __init__(self,reference,previous=None):
        old=previous.references if isinstance(previous,SceneryReferences) else ([previous] if previous is not None else [])
        self.references=([r for r in old if 0<=reference.captured-r.captured<=2]+[reference])[-5:]
        self.rolling=previous.rolling if isinstance(previous,SceneryReferences) else None
        self.failure=None

    def add(self,reference):
        # Map publication can overlap an optical-flow update. Preserve this
        # bank's rolling track instead of copying a soon-to-be-outdated pointer
        # into a replacement bank while align() is still finishing.
        self.references=([r for r in self.references if 0<=reference.captured-r.captured<=2]+[reference])[-5:]

    def align(self,image,captured,panel):
        self.failure='expired-reference'
        # A short fresh step survives camera movement better than repeatedly
        # tracking from a half-second-old picture. The absolute origin still
        # expires after two seconds; rebasing never extends that lifetime.
        candidates=sorted(self.references,key=lambda r:r.captured,reverse=True)
        if self.rolling is not None:
            newer=[r for r in candidates if r.captured>self.rolling.origin_at]
            older=[r for r in candidates if r.captured<=self.rolling.origin_at]
            candidates=newer+[self.rolling]+older
        prepared=(cv2.resize(cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY),
                  (round(image.width*.5),round(image.height*.5)),interpolation=cv2.INTER_AREA),
                  registration_mask(image.size,panel))
        for reference in candidates:
            origin=getattr(reference,'origin_at',reference.captured)
            if not 0<=captured-origin<=2:continue
            result=reference.align(image,captured,panel,prepared)
            if result is not None:
                if reference is self.rolling:
                    relative=result.screen_to_map[:,:2]@np.linalg.inv(reference.origin_matrix[:,:2])
                    scale=float(np.linalg.norm(relative[:,0]))
                    angle=float(np.degrees(np.arctan2(relative[1,0],relative[0,0])))
                    if not .985<=scale<=1.015 or abs(angle)>.3:
                        self.failure='rolling-camera-drift';continue
                self.failure=None
                if reference.captured<captured<=origin+2:
                    new=reference.following(result,captured)
                    new.origin_at=origin
                    new.origin_matrix=getattr(reference,'origin_matrix',reference.screen_to_map).copy()
                    if new.usable(12):self.rolling=new
                return result
            if reference.failure!='expired-reference':self.failure=reference.failure
        return None


class GrowingRings:
    """Confirm expansion about a stable world-space centre, not a static red ring."""
    def __init__(self):self.previous=[];self.previous_at=None;self.history=[]

    def seeds(self,view,captured):
        if view is None:return []
        inverse=cv2.invertAffineTransform(view.screen_to_map)
        scale=float(np.linalg.norm(view.screen_to_map[:,0]));result=[]
        for at,items in reversed(self.history):
            if not 0<captured-at<=.2:continue
            for centre,radius,support,_ in sorted(items,key=lambda item:-item[2]):
                if radius/scale<60:continue
                point=inverse@np.append(centre,1.)
                if all(np.linalg.norm(point-np.array(old[:2]))>18 for old in result):
                    result.append((*point,radius/scale))
        return result[:3]

    def observe(self,rings,view,captured,size,allowed,anchor=None):
        result=np.zeros((size[1],size[0]),np.uint8)
        if view is None:
            self.previous=[];self.previous_at=None;self.history=[]
            return result
        scale=float(np.linalg.norm(view.screen_to_map[:,0]))
        current=[(view.screen_to_map@np.array([x,y,1.]),radius*scale,support,(x,y,radius))
                 for x,y,radius,support,run in rings]
        self.history=[(at,items) for at,items in self.history if .025<=captured-at<=.4]
        for centre,radius,support,screen in current:
            matches=[]
            confirmed=False
            for at,items in self.history:
                gap=captured-at
                for old,old_radius,old_support,_ in items:
                    growth=(radius-old_radius)/scale
                    shift=np.linalg.norm(centre-old)/scale
                    expanding=(radius/scale>=85 and 30*gap<=growth<=260*gap and growth>=3)
                    # A moving flattened target marker can fit short arcs of
                    # several larger circles with an apparently fixed centre.
                    # General two-frame expansion needs broad arc support;
                    # weaker rims require the separate three-frame or registered
                    # newly-visible deck-rim evidence below.
                    strong=min(support,old_support)>=70 and max(support,old_support)>=100
                    # A short arc on an oval target ring can produce a wandering
                    # circle fit. Require the growing rim's centre to stay put.
                    if expanding and strong and shift<=8 and (growth>=8 or min(support,old_support)>=65):
                        confirmed=True
                    # A rim centred on the configured character can initially
                    # expose only a short arc behind the party. Require strong
                    # growth and a strengthening arc at that exact centre;
                    # arbitrary short arcs keep the stricter general threshold.
                    if (anchor is not None and np.linalg.norm(np.array(screen[:2])-anchor)<=3 and
                            radius/scale>=95 and shift<=2 and gap>=.05 and
                            12<=growth<=260*gap and old_support>=40 and support>=70 and
                            support-old_support>=15):
                        confirmed=True
                    # A well exposed early rim can be confirmed before it reaches
                    # full radius. Its stronger arc and centre constraints are
                    # deliberately stricter than the large, partly hidden case.
                    if (radius/scale>=80 and min(support,old_support)>=80 and shift<=4 and
                            gap>=.05 and 15<=growth<=350*gap):
                        confirmed=True
                    if shift<=8 and min(support,old_support)>=70:
                        matches.append((at,old_radius/scale))
            # A fading rim can lose arc support while continuing to expand.
            # Require two earlier strong arcs and three monotonic radii at one
            # world-space centre, rather than weakening the two-frame check.
            if radius/scale>=80 and support>=40:
                for at,items in self.history:
                    span=captured-at
                    if not .12<=span<=.3:continue
                    for old,old_radius,old_support,_ in items:
                        growth=(radius-old_radius)/scale
                        if old_support<80 or np.linalg.norm(centre-old)/scale>4 or not 12<=growth<=200*span:continue
                        for mt,middle_items in self.history:
                            if not at+.04<=mt<=captured-.04:continue
                            if any(ms>=70 and np.linalg.norm(mc-centre)/scale<=4 and
                                   old_radius+3*scale<=mr<=radius-3*scale
                                   for mc,mr,ms,_ in middle_items):confirmed=True
            # Small effects need an actual three-frame expansion, never just a
            # new red patch or two reads of an unchanging target ring.
            for at,old_radius in matches:
                span=captured-at
                growth=radius/scale-old_radius
                middle=[(mt,mr) for mt,mr in matches if at+.04<=mt<=captured-.04 and old_radius-2<=mr<=radius/scale-3]
                if radius/scale>=75 and span>=.12 and 15<=growth<=260*span and middle:
                    confirmed=True
            if confirmed:
                x,y,r=screen
                cv2.circle(result,(round(x),round(y)),round(r),255,cv2.FILLED)
        self.previous=current;self.previous_at=captured
        if current:self.history.append((captured,current))
        return cv2.bitwise_and(result,allowed)


class PartialWarnings:
    """Small exposed patches need stable map-space shape, not two red flashes.

    Red spinning attacks can overlap for two frames. Require three distinct
    observations across at least 0.18s with consistent area and footprint.
    """
    def __init__(self):self.history=[]

    def observe(self,mask,view,captured):
        result=np.zeros_like(mask)
        if view is None:
            self.history=[];return result
        scale=float(np.linalg.norm(view.screen_to_map[:,0]))
        self.history=[(at,items) for at,items in self.history if 0<captured-at<=.45]
        current=[]
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            polygon=cv2.convexHull(cv2.transform(contour.astype(np.float32),view.screen_to_map))
            area=cv2.contourArea(polygon)
            if area<=0:continue
            centre=polygon.reshape(-1,2).mean(axis=0)
            observations=[]
            for at,items in self.history:
                if captured-at<.04:continue
                for old,old_area,old_centre in items:
                    ratio=area/old_area
                    # The centroid of the *visible* patch shifts when an actor
                    # covers one side. Containment below still bounds that shift.
                    max_shift=35 if ratio<.65 else 14
                    if not .25<=ratio<=1.55 or np.linalg.norm(centre-old_centre)>max_shift*scale:continue
                    overlap,_=cv2.intersectConvexConvex(polygon,old)
                    coverage=overlap/min(area,old_area)
                    # Actors can cover most of an existing patch. Accept that
                    # contraction only when the smaller patch stays inside the
                    # old footprint; a sweeping slash cannot relocate evidence.
                    if coverage>=(.94 if ratio<.65 else .6):
                        observations.append(at);break
            if len(observations)>=2 and captured-min(observations)>=.18:
                cv2.drawContours(result,[contour],-1,255,cv2.FILLED)
            current.append((polygon,area,centre))
        # Repeated reads of one frame never contribute extra observations.
        self.history.append((captured,current))
        return result


class FlashEvidence:
    def __init__(self, panel, anchor=(.5,.53), executor=None):
        self.panel = panel
        self.anchor=anchor
        self.previous = None
        self.previous_at = None
        self.rings=GrowingRings()
        from .floor_scan import FloorEvidence
        self.floor=FloorEvidence()
        self.executor=executor
        self.floor_future=None
        self.floor_result=None
        self.rim_floor=deque(maxlen=5)

    def observe(self, image, captured, reference=None, floor_scan=True):
        aligned=reference.align(image,captured,self.panel) if reference is not None else None
        self.view=aligned
        self.map_aligned=aligned is not None
        background,walkable=(aligned.background,aligned.walkable) if aligned is not None else (None,None)
        allowed=world_mask(image.size,self.panel);rings=[]
        if aligned is not None:
            # Half-resolution floor analysis retains full-resolution map matching
            # and scales shape-size thresholds back to the normalized viewport.
            size=(image.width//2,image.height//2)
            small=lambda data,mode=cv2.INTER_AREA:cv2.resize(data,size,interpolation=mode)
            from PIL import Image
            sx,sy=image.width/size[0],image.height/size[1]
            seeds=[(x/sx,y/sy,r/sx) for x,y,r in self.rings.seeds(aligned,captured)]
            # A circle aimed at the camera's character position may expose too
            # little arc for a stable Hough centre. These are proposals only;
            # fresh red floor, clear outer floor and temporal geometry must
            # still confirm them before any movement is authorized.
            seeds.extend((image.width*self.anchor[0]/sx,image.height*self.anchor[1]/sy,r/sx) for r in (55,90,125,160))
            small_image=Image.fromarray(small(np.asarray(image)))
            small_allowed=small(allowed,cv2.INTER_NEAREST)
            small_background=small(background)
            small_walkable=small(walkable,cv2.INTER_NEAREST)
            clear_before=None;onsets=[]
            for old_at,old_matrix,old_clear in self.rim_floor:
                if .025<=captured-old_at<=.25:
                    transform=cv2.invertAffineTransform(aligned.screen_to_map)@np.vstack((old_matrix,[0,0,1]))
                    transform=np.diag([1/sx,1/sy])@transform@np.diag([sx,sy,1])
                    prior=cv2.warpAffine(old_clear,transform,size,flags=cv2.INTER_NEAREST)
                    clear_before=prior if clear_before is None else cv2.bitwise_or(clear_before,prior)
            warning_regions(small_image,small_allowed,small_background,small_walkable,
                early=True,rings=rings,scale=.5,ring_seeds=seeds,ring_only=True,
                ring_clear_before=clear_before,ring_onsets=onsets)
            clear=((colour_distance(np.asarray(small_image),small_background)<25)&(small_allowed>0)&(small_walkable>0)).astype(np.uint8)*255
            # A faint first flash must not erase the clear-floor evidence needed
            # to recognize the stronger next frame. Every pixel still needs an
            # actual registered clear observation within the last quarter-second.
            self.rim_floor.append((captured,aligned.screen_to_map.copy(),clear))
            rings=[(x*sx,y*sy,r*sx,support,run) for x,y,r,support,run in rings]
            anchor=np.array(image.size)*self.anchor
            ring_mask=self.rings.observe(rings,aligned,captured,image.size,allowed,anchor)
            for x,y,r in onsets:
                cv2.circle(ring_mask,(round(x*sx),round(y*sy)),round(r*sx),255,cv2.FILLED)
            ring_mask=cv2.bitwise_and(ring_mask,allowed)
            self.ring_candidates=len(rings);self.ring_confirmed=bool(ring_mask.any())
            if not floor_scan:
                self.raw=ring_mask
                self.sources=['ring'] if self.ring_confirmed else []
                return ring_mask if self.ring_confirmed else None
            if self.executor is not None:
                if self.floor_future is not None and self.floor_future.done():
                    self.floor_result=self.floor_future.result()
                    self.floor_future=None
                if self.floor_future is None:
                    # Only one pending job per detector: no stale-frame backlog.
                    self.floor_future=self.executor.submit(self.floor.observe,small_image,small_allowed,
                        small_background,small_walkable,aligned,captured,image.size)
                projected=self.floor_result.project(aligned,captured,image.size) if self.floor_result else None
                floor_raw,floor_mask=projected if projected is not None else (np.zeros_like(allowed),np.zeros_like(allowed))
                self.raw=cv2.bitwise_or(floor_raw,ring_mask)
                combined=cv2.bitwise_and(cv2.bitwise_or(floor_mask,ring_mask),allowed)
                self.sources=(list(self.floor_result.sources) if projected is not None else [])+(['ring'] if self.ring_confirmed else [])
                return combined if combined.any() else None
            result=self.floor.observe(small_image,small_allowed,small_background,small_walkable,
                                      aligned,captured,image.size)
            self.raw=cv2.bitwise_or(result.raw,ring_mask)
            self.sources=list(result.sources)+(['ring'] if self.ring_confirmed else [])
            combined=cv2.bitwise_and(cv2.bitwise_or(result.mask,ring_mask),allowed)
            return combined if combined.any() else None
        else:
            self.rim_floor.clear()
            if not floor_scan:
                self.rings.observe([],None,captured,image.size,allowed)
                self.ring_candidates=0;self.ring_confirmed=False
                self.raw=np.zeros_like(allowed);self.sources=[]
                return None
            mask=warning_regions(image,allowed,early=True)
            ring_mask=self.rings.observe([],None,captured,image.size,allowed)
            self.ring_candidates=0;self.ring_confirmed=False
        self.raw=mask
        fresh = self.previous_at is not None and .025 <= captured-self.previous_at <= .3
        confirmed = (fresh and self.previous is not None and
                     bool(cv2.bitwise_and(mask, self.previous).any()))
        self.previous, self.previous_at = mask, captured
        self.sources=['floor'] if confirmed else []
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
    def __init__(self, capture, panel, go_at=None, anchor=(.5,.53)):
        self.capture = capture
        self.floor_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='Floor warnings')
        self.detector = FlashEvidence(panel,anchor,self.floor_executor)
        self.panel=panel
        self.panel_generation=0
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.signal = None
        self.latest_sample = None
        self.latest_warning_sample = None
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
        self.confirmation_counts={}
        self.first_at = self.last_at = None
        self.error = None
        self.health = CharacterHealth()
        self.health_readable_frames = 0
        self.thread = threading.Thread(target=self._run, daemon=True, name='Warning scan')
        self.thread.start()

    def set_reference(self,image,view,captured,panel=None,check_panel=False):
        if view is None or view.background is None:return
        if not check_panel:panel=self.panel
        reference=SceneryReference(image,view,captured,panel)
        if not reference.usable(12):return
        with self.lock:
            if not check_panel or panel==self.panel:
                if isinstance(self.reference,SceneryReferences):self.reference.add(reference)
                else:self.reference=SceneryReferences(reference,self.reference)

    def set_panel(self,panel):
        with self.lock:
            if panel==self.panel:return
            self.panel=panel
            self.panel_generation+=1
            self.signal=None
            self.latest_sample=None
            self.latest_warning_sample=None
            # The worker owns temporal state. Registered history remains in map
            # coordinates across a HUD change; new masks exclude the new panel.
            # Discard old published samples, not the growing-rim observations.

    def sample(self,after=0.,max_age=.45):
        with self.lock:
            sample=self.latest_sample
            warning=getattr(self,'latest_warning_sample',None)
        # Preserve one unconsumed flash, together with its own registered view.
        # A later clear/off frame must not erase it before the runner sees it.
        # The same freshness bound applies; this is not a stale-frame queue.
        if warning is not None and warning.captured>after and time.monotonic()-warning.captured<=max_age:
            return warning
        if sample is None or sample.captured<=after or time.monotonic()-sample.captured>max_age:return None
        return sample

    def evidence(self,view,captured,size):
        with self.lock:
            mask=self.memory.project(view,captured,size)
            return mask,self.memory.onset if mask is not None else None

    def timing(self,enemies,warning,captured):
        if enemies is not None:self.combat_frames=self.combat_frames+1 if enemies else 0
        if self.combat_at is None and self.combat_frames>=2:
            self.combat_at=captured
            offset=f'{captured-self.go_at:.2f}s after Go' if self.go_at is not None else 'Go time unavailable'
            self.timing_events.append(f'Combat timing: boss health display first confirmed ({offset}); this is an observed combat marker, not exact aggro time.')
        if warning:
            if self.last_warning_at is None or captured-self.last_warning_at>3.5:
                offsets=[]
                if self.go_at is not None:offsets.append(f'{captured-self.go_at:.2f}s after Go')
                if self.combat_at is not None:offsets.append(f'{captured-self.combat_at:.2f}s after first boss health display')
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
                        confirmation_sources=dict(self.confirmation_counts),
                        map_frames=self.map_frames,
                        map_rejections=dict(self.map_rejections),
                        health_readable_frames=self.health_readable_frames,
                        checks_per_second=round((self.frames-1)/elapsed, 1) if elapsed else 0,
                        error=self.error)

    def health_events(self):
        with self.lock:return self.health.drain()

    def _run(self):
        last = 0.
        generation=-1
        try:
            while not self.stopped.is_set():
                started = time.monotonic()
                frame = self.capture.latest(after=last)
                # Keep sampling current video. Catch-up batches spent most of
                # their budget on neighbouring old frames, then skipped over
                # the next thin pulse. Temporal evidence lives in map space;
                # it does not require processing a capture backlog.
                frames=[frame] if frame is not None else []
                for index,frame in enumerate(frames):
                    if self.stopped.is_set():break
                    full_scan=index==len(frames)-1
                    native, captured = frame
                    image = normalized(native)
                    with self.lock:
                        detector,reference,memory=self.detector,self.reference,self.memory
                        current,panel=self.panel_generation,self.panel
                    if generation!=current:
                        detector.panel=panel
                        detector.previous=None;detector.previous_at=None
                        generation=current
                    mask = detector.observe(image, captured, reference,floor_scan=full_scan)
                    health = read_health(image) if full_scan else None
                    enemies=boss_bar(image) if full_scan else None
                    last = captured
                    with self.lock:
                        if current!=self.panel_generation:continue
                        self.timing(enemies,mask is not None,captured)
                        memory.observe(mask,detector.view,captured)
                        retained=memory.project(detector.view,captured,image.size) if mask is None else None
                        if retained is not None:
                            retained=cv2.bitwise_and(retained,world_mask(image.size,panel))
                            if not retained.any():retained=None
                        active=mask if mask is not None else retained
                        self.latest_sample=ScanFrame(native,captured,image,active,
                            detector.view,memory.onset if active is not None else None,retained is not None,detector.raw)
                        if mask is not None:self.latest_warning_sample=self.latest_sample
                        if full_scan or mask is not None:self.health.observe(health,captured,warning=mask is not None)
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
                            for source in detector.sources:
                                self.confirmation_counts[source]=self.confirmation_counts.get(source,0)+1
                            self.hits += 1
                            self.signal = (native, captured, image, mask)
                # Processing itself bounds the scan rate. Do not add another
                # Windows timer tick after a frame already took the full budget.
                # An idle feed still waits, so missing frames cannot busy-spin.
                self.stopped.wait(max(0 if frame is not None else .005, .025-(time.monotonic()-started)))
        except Exception as exc:
            with self.lock:
                self.error = str(exc)

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=2)
        self.floor_executor.shutdown(wait=True,cancel_futures=True)
        with self.lock:
            pending=self.detector.floor_future
            if pending is not None and pending.done() and not pending.cancelled() and pending.exception() is not None:
                self.error=self.error or f'Floor warning worker: {pending.exception()}'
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
                    view=self.navigator.locate(image,panel,prefer_recent=True)
                    self.attempts+=1;self.matches+=int(view is not None)
                    with self.lock:
                        if current==self.generation and not self.stopped.is_set():
                            self.scanner.set_reference(image,view,captured,panel,check_panel=True)
                    last=captured
                self.stopped.wait(max(.01,.25-(time.monotonic()-started)))
        except Exception as exc:self.error=str(exc)

    def stats(self):return dict(attempts=self.attempts,matches=self.matches,error=self.error)

    def close(self):self.stopped.set();self.thread.join(timeout=3)
