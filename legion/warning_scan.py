"""Scan the video independently of map registration; never send input here."""
from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import cv2
import numpy as np

from .avoidance import RingPreparation, warning_regions, world_mask, colour_distance, warning_surface, warning_observation_mask
from .vision import normalized
from .navigation import MapView, registration_mask, valid_transform
from .health import CharacterHealth, read_health
from .combat_panel import boss_bar
from .floor_scan import overlapping_floor_regions
from PIL import Image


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
    def __init__(self, image, view, captured, panel, reuse_points=False):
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
        matched=getattr(view,'scenery_points',None)
        if reuse_points and matched is not None:
            # These are inlier scenery points from this exact registered frame,
            # just as in rebase(). Track their actual captured pixels; do not run
            # another corner search on the dispatch deadline. align() still
            # requires fresh, distributed patch/flow agreement on the new frame.
            points=np.asarray(matched).reshape(-1,2)
            xy=np.rint(points).astype(int);w,h=image.size
            points=points[(xy[:,0]>=2)&(xy[:,0]<w-2)&(xy[:,1]>=2)&(xy[:,1]<h-2)]
            xy=np.rint(points).astype(int)
            if len(points):
                mask=registration_mask(image.size,panel)
                points=points[mask[xy[:,1],xy[:,0]]>0]
            if len(points)>=30 and (np.ptp(points,axis=0)>=[130,150]).all():
                self.points=np.float32(points*np.array(small_size)/np.array(image.size)).reshape(-1,1,2)
                return
        agreement=colour_distance(np.asarray(image),view.background)<25
        mask=registration_mask(image.size,panel,image)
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
        # Most combat frames have a stationary camera. Distributed map-verified
        # patches may differ only by tiny decoding noise to skip optical flow.
        # Changed scenery or insufficient support still requires normal flow.
        xy=np.rint(source).astype(int)
        inside=((xy[:,0]>=4)&(xy[:,0]<gray.shape[1]-4)&
                (xy[:,1]>=4)&(xy[:,1]<gray.shape[0]-4))
        stationary=np.zeros(len(source),bool)
        candidates=np.flatnonzero(inside)
        allowed=prepared[1] if prepared is not None else None
        if len(candidates)>=18:
            offsets=np.arange(-4,5)
            xs=xy[candidates,0,None,None]+offsets[None,None,:]
            ys=xy[candidates,1,None,None]+offsets[None,:,None]
            difference=np.abs(gray[ys,xs].astype(np.int16)-self.gray[ys,xs])
            unchanged=(difference.max(axis=(1,2))<=3)&(difference.mean(axis=(1,2))<=.6)
            stationary[candidates]=unchanged
            full=source*np.array(self.size)/np.array([gray.shape[1],gray.shape[0]])
            if allowed is None:allowed=registration_mask(image.size,panel,image)
            locations=np.rint(full).astype(int)
            stationary[candidates]&=allowed[locations[candidates,1],locations[candidates,0]]>0
            selected=full[stationary]
            if (len(selected)>=30 and len(selected)>=len(source)*.6 and
                    np.ptp(selected[:,0])>=130 and np.ptp(selected[:,1])>=150):
                # Keep the original pixels for the next comparison. Otherwise
                # repeated small differences could accumulate into camera drift.
                self.aligned_gray=self.gray
                return MapView(self.screen_to_map.copy(),self.walkable,len(selected),0.,
                               self.background,'scanner-stationary',selected)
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
        # This is still the same immutable frame and panel layout. Reuse its
        # HUD exclusion mask if the stationary check already computed it.
        if allowed is None:allowed=registration_mask(image.size,panel,image)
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
                  registration_mask(image.size,panel,image))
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
    def __init__(self):self.previous=[];self.previous_at=None;self.history=[];self.arc_history=[]

    def coherent_arcs(self,arcs,view,captured,size,anchor,*,sector=False):
        result=np.zeros((size[1],size[0]),np.uint8)
        maximum_gap=.3 if sector else .2
        self.arc_history=[item for item in self.arc_history if 0<captured-item[0]<=maximum_gap]
        if view is None or anchor is None:
            self.arc_history=[];return result
        scale=float(np.linalg.norm(view.screen_to_map[:,0]))
        current=[]
        for x,y,radius,arc in arcs:
            minimum_radius,maximum_radius=(70,240) if sector else (90,180)
            if np.linalg.norm(np.array((x,y))-anchor)>3 or not minimum_radius<=radius<=maximum_radius:continue
            centre=view.screen_to_map@np.array([x,y,1.])
            for at,old,old_radius,old_arc,old_matrix in self.arc_history:
                gap=captured-at;growth=radius-old_radius/scale
                # At 15-30 observed frames/s, adjacent usable flash frames can
                # be only 50-70ms apart. Require measurable outward motion and
                # its rate, rather than waiting for a fixed 75ms/10px jump.
                # Recorded cone sweeps traverse 50px in 100ms. Circle growth
                # limits rejected those genuine frames before solid fill.
                maximum_growth=650 if sector else 260
                if not .045<=gap<=maximum_gap or not max(5,70*gap)<=growth<=maximum_growth*gap:continue
                if np.linalg.norm(centre-old)>2*scale:continue
                relative=view.screen_to_map[:,:2]@np.linalg.inv(old_matrix)
                if abs(np.degrees(np.arctan2(relative[1,0],relative[0,0])))>.3:continue
                shared=arc&old_arc
                wrapped=np.pad(np.tile(shared,2),(1,1))
                boundaries=np.flatnonzero(np.diff(wrapped.astype(np.int8)))
                if not len(boundaries):continue
                lengths=boundaries[1::2]-boundaries[::2]
                longest=int(lengths.max());count=int(shared.sum())
                confirmed=count>=(25 if sector else 30) and longest>=25
                # Actors can split the first rim into separated exposed pieces.
                # Accept those only when a stronger later arc expands at the
                # same centre and preserves two well-separated angular pieces.
                # One short red slash, or two nearby pieces, is insufficient.
                if not confirmed and count>=20 and longest>=12 and growth>=10 and arc.sum()>=60 and old_arc.sum()>=30:
                    best=int(np.argmax(lengths));start=int(boundaries[::2][best])
                    remaining=shared.copy()
                    remaining[np.arange(start-30,start+longest+30)%360]=False
                    edges=np.flatnonzero(np.diff(np.pad(np.tile(remaining,2),(1,1)).astype(np.int8)))
                    confirmed=bool(len(edges) and np.max(edges[1::2]-edges[::2])>=4)
                if confirmed:
                    cv2.circle(result,(round(x),round(y)),round(radius),255,cv2.FILLED)
            current.append((captured,centre,radius*scale,arc,view.screen_to_map[:,:2].copy()))
        self.arc_history.extend(current)
        return result

    def seeds(self,view,captured):
        if view is None:return []
        inverse=cv2.invertAffineTransform(view.screen_to_map)
        scale=float(np.linalg.norm(view.screen_to_map[:,0]));result=[]
        for at,items in reversed(self.history):
            if not 0<captured-at<=.3:continue
            for centre,radius,support,_ in sorted(items,key=lambda item:-item[2]):
                if radius/scale<45 or (radius/scale<60 and support<80):continue
                point=inverse@np.append(centre,1.)
                if all(np.linalg.norm(point-np.array(old[:2]))>18 for old in result):
                    result.append((*point,radius/scale))
        return result[:6]

    def observe(self,rings,view,captured,size,allowed,anchor=None,arcs=()):
        result=np.zeros((size[1],size[0]),np.uint8)
        if view is None:
            self.previous=[];self.previous_at=None;self.history=[];self.arc_history=[]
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
        if arcs:result=cv2.bitwise_or(result,self.coherent_arcs(arcs,view,captured,size,anchor))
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
        self.history=[(at,items) for at,items in self.history if 0<captured-at<=.6]
        current=[]
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            polygon=cv2.convexHull(cv2.transform(contour.astype(np.float32),view.screen_to_map))
            area=cv2.contourArea(polygon)
            if area<=0:continue
            centre=polygon.reshape(-1,2).mean(axis=0)
            observations=[]; broad_fixed=False
            for at,items in self.history:
                if captured-at<.04:continue
                for old,old_area,old_centre in items:
                    ratio=area/old_area
                    # The centroid of the *visible* patch shifts when an actor
                    # covers one side. Containment below still bounds that shift.
                    max_shift=35 if ratio<.65 else 14
                    if not .25<=ratio<=4:continue
                    shift=np.linalg.norm(centre-old_centre)
                    overlap,_=cv2.intersectConvexConvex(polygon,old)
                    coverage=overlap/min(area,old_area)
                    stable=np.linalg.norm(polygon.reshape(-1,1,2)-old.reshape(1,-1,2),axis=2).min(axis=1)<=4*scale
                    vertices=polygon.reshape(-1,2)[stable]
                    fixed_edge=len(vertices)>=2 and np.linalg.norm(np.ptp(vertices,axis=0))>=40*scale
                    # The visible portion grows as a faint cone brightens or
                    # an actor uncovers it. A broad, contained patch with an
                    # unchanged outer edge can confirm on two fresh frames.
                    # Translation, tiny patches and long gaps do not qualify.
                    broad_fixed|=(min(area,old_area)>=4000*scale**2 and coverage>=.85 and
                                  fixed_edge and shift<=35*scale and .06<=captured-at<=.22)
                    if ratio>1.55:continue
                    large_occluded=(min(area,old_area)>=6000*scale**2 and coverage>=.85 and
                                    shift<=35*scale and fixed_edge)
                    if shift>max_shift*scale and not large_occluded:continue
                    # Actors can cover most of an existing patch. Accept that
                    # contraction only when the smaller patch stays inside the
                    # old footprint; a sweeping slash cannot relocate evidence.
                    if coverage>=(.94 if ratio<.65 else .6):
                        observations.append(at);break
            consecutive=any(captured-first>=.18 and .04<=second-first<=.3 and .04<=captured-second<=.3
                            for first in observations for second in observations)
            if consecutive or broad_fixed:
                cv2.drawContours(result,[contour],-1,255,cv2.FILLED)
            current.append((polygon,area,centre))
        # Repeated reads of one frame never contribute extra observations.
        self.history.append((captured,current))
        return result


class RimOnsets:
    """Disambiguate off-centre arcs on stone from white-edged attack strokes."""
    def __init__(self):self.history=[]

    def observe(self,onsets,view,captured,size,anchor,strong_onsets=()):
        result=np.zeros((size[1],size[0]),np.uint8)
        self.history=[row for row in self.history if .025<=captured-row[0]<=.25]
        if view is None:self.history=[];return result
        strong=set(tuple(float(v) for v in row) for row in strong_onsets)
        scale=float(np.linalg.norm(view.screen_to_map[:,0]));current=[]
        for x,y,radius in onsets:
            world=view.screen_to_map@np.array([x,y,1.])
            # Compact actor/attack arcs can fit a small circle near the party.
            # Their first-frame shortcut needs the independently supplied
            # character centre, as in warning_rings' compact-rim path. Larger
            # rims keep the allowance for a partly hidden fitted centre.
            centre_limit=3 if radius<80 else 40
            centred=anchor is not None and np.linalg.norm(np.array([x,y])-anchor)<=centre_limit
            # On bright stone a white attack edge can falsely resemble the
            # clear inner floor required by an onset. Yellow deck/sand rims
            # retain the existing first-observation path: their independently
            # verified green/blue floor ratios do not have that ambiguity.
            background=getattr(view,'background',None);warm=False
            if background is not None:
                angles=np.arange(0,360,15)*np.pi/180
                points=np.rint(np.array([x,y])+radius*np.column_stack((np.cos(angles),np.sin(angles)))).astype(int)
                h,w=background.shape[:2]
                inside=(points[:,0]>=0)&(points[:,0]<w)&(points[:,1]>=0)&(points[:,1]<h)
                if inside.all():
                    r,g,b=background[points[:,1],points[:,0]].astype(np.float32).T
                    warm=np.mean((g>b*2)&(r-g>25))>=.75
            supported=any(np.linalg.norm(world-old)/scale<=8 and
                          -3<=(radius-old_radius/scale)<=260*(captured-at)
                          for at,old,old_radius in self.history)
            if centred or warm or supported or (x,y,radius) in strong:
                cv2.circle(result,(round(x),round(y)),round(radius),255,cv2.FILLED)
            current.append((captured,world,radius*scale))
        self.history.extend(current)
        return result


@dataclass(frozen=True)
class WarningEvidence:
    source: str
    captured: float
    mask: np.ndarray


class FlashEvidence:
    def __init__(self, panel, anchor=(.5,.53), executor=None):
        self.panel = panel
        self.anchor=anchor
        self.previous = None
        self.previous_at = None
        self.rings=GrowingRings()
        self.sectors=GrowingRings()
        self.onsets=RimOnsets()
        from .floor_scan import FloorEvidence
        self.floor=FloorEvidence()
        self.executor=executor
        self.floor_future=None
        self.floor_result=None
        self.last_wide_ring_search=None
        self.rim_floor=deque(maxlen=5)
        self.rim_floor_size=None
        # Separate original-source clear evidence for one outage recovery.
        # This is not warning memory, and it never advances an old source time.
        self.recovery_floor=deque(maxlen=5)
        self.recovery_outage_at=None
        self.recovery_panel=None

    def observe(self, image, captured, reference=None, floor_scan=True,ring_search=True,validated_view=None,early_evidence=None):
        # A projected result keeps its detector/source-frame identity. Matching
        # it to newer camera pixels is not another independent observation.
        self.source_observations=()
        self.evidence_masks=()
        # Clear masks use the original viewport's half-resolution sampling.
        # A changed viewport (even one odd pixel) needs new mapped evidence.
        if self.rim_floor_size!=image.size:
            self.rim_floor.clear();self.rim_floor_size=image.size
            self.recovery_floor.clear();self.recovery_outage_at=None
        panel_key=tuple(self.panel) if self.panel is not None else None
        if panel_key!=self.recovery_panel:
            self.recovery_floor.clear();self.recovery_outage_at=None
            self.recovery_panel=panel_key
        self.recovery_floor=deque((row for row in self.recovery_floor
            if 0<=captured-row[0]<=.8),maxlen=5)
        self.recovery_used=False
        # The independent worker searches arbitrary circle centres; the video
        # scanner checks the character's immediate surroundings on every frame.
        if self.executor is not None:ring_search=False
        self.map_handoff=None
        aligned=validated_view(image,captured,self.panel) if validated_view is not None else None
        if aligned is not None:self.map_handoff='before'
        else:
            aligned=reference.align(image,captured,self.panel) if reference is not None else None
            # The independent map worker may finish this exact capture while
            # local flow is failing. Recheck once, without repeating detection
            # or applying an older pose to newer pixels.
            if aligned is None and validated_view is not None:
                aligned=validated_view(image,captured,self.panel)
                if aligned is not None:self.map_handoff='after_failure'
        self.view=aligned
        self.map_aligned=aligned is not None
        background,walkable=(aligned.background,aligned.walkable) if aligned is not None else (None,None)
        allowed=warning_observation_mask(image.size,self.panel);rings=[]
        if aligned is not None:
            if self.floor_future is not None and self.floor_future.done():
                self.floor_result=self.floor_future.result()
                self.floor_future=None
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
            if not ring_search:
                # Preserve recently observed off-centre rims. Replacing them
                # with leader-only seeds loses warnings aimed at followers.
                seeds=[(x/sx,y/sy,(r+delta)/sx) for x,y,r in self.rings.seeds(aligned,captured)
                       for delta in range(0,81,4)]
                seeds.extend((image.width*self.anchor[0]/sx,image.height*self.anchor[1]/sy,r/sx) for r in range(50,196,5))
            small_image=Image.fromarray(small(np.asarray(image)))
            small_allowed=small(allowed,cv2.INTER_NEAREST)
            small_background=small(background)
            small_walkable=small(walkable,cv2.INTER_NEAREST)
            # Followers can stand outside the camera leader's 250px window.
            # Keep the quick arc scan on all permitted battlefield pixels;
            # clipping a follower's rim delays confirmation until it fills.
            # Colour, clear-floor and temporal geometry checks stay unchanged.
            ring_allowed=small_allowed
            clear_before=None;onsets=[];strong_onsets=[];arcs=[]
            for old_at,old_matrix,old_clear in self.rim_floor:
                if .025<=captured-old_at<=.25:
                    if np.array_equal(old_matrix,aligned.screen_to_map):
                        prior=old_clear
                    else:
                        transform=cv2.invertAffineTransform(aligned.screen_to_map)@np.vstack((old_matrix,[0,0,1]))
                        transform=np.diag([1/sx,1/sy])@transform@np.diag([sx,sy,1])
                        prior=cv2.warpAffine(old_clear,transform,size,flags=cv2.INTER_NEAREST)
                    clear_before=prior if clear_before is None else cv2.bitwise_or(clear_before,prior)
            recovery_before=None
            if self.recovery_outage_at is not None and 0<captured-self.recovery_outage_at<=.8:
                for old_at,old_matrix,old_clear in self.recovery_floor:
                    if not .25<captured-old_at<=.8:continue
                    if np.array_equal(old_matrix,aligned.screen_to_map):prior=old_clear
                    else:
                        transform=cv2.invertAffineTransform(aligned.screen_to_map)@np.vstack((old_matrix,[0,0,1]))
                        transform=np.diag([1/sx,1/sy])@transform@np.diag([sx,sy,1])
                        prior=cv2.warpAffine(old_clear,transform,size,flags=cv2.INTER_NEAREST)
                    recovery_before=prior if recovery_before is None else cv2.bitwise_or(recovery_before,prior)
            # Only this first independently registered source may consume the
            # recovery channel. Another registered frame cannot keep it alive.
            self.recovery_outage_at=None
            self.recovery_used=recovery_before is not None
            wide=(self.last_wide_ring_search is None or captured-self.last_wide_ring_search>=.5)
            floor_submitted=False
            # The quick producer completes this before submitting the one wide
            # job. No backlog, wait or evidence from another source is shared.
            # A pending floor job can finish during the quick scan. Prepare
            # this frame for that opening; if it stays busy, the local holder
            # is discarded without queuing work or retaining another frame.
            ring_preparation=(RingPreparation(small_image,ring_allowed,small_background,small_walkable,.5)
                if wide and self.executor is not None and floor_scan else None)
            if self.executor is not None and floor_scan and self.floor_future is None and not wide:
                # Plain floor analysis does not depend on this frame's rim
                # proposals. Let its one worker run during the quick scan so a
                # completed confirmation can join this same registered frame.
                self.floor_future=self.executor.submit(self.floor.observe,small_image,small_allowed,
                    small_background,small_walkable,aligned,captured,image.size,None)
                floor_submitted=True
            # Sector evidence is independent of circle proposals. Deliver a
            # confirmed current sweep before the slower ring search, then keep
            # processing every detector on this same source frame as usual.
            anchor=np.array(image.size)*self.anchor
            from .avoidance import sector_rim_arcs
            sector_onsets=[]
            sector_arcs=sector_rim_arcs(np.asarray(small_image),small_background,small_allowed,
                small_walkable,tuple(anchor/[sx,sy]),clear_before=clear_before,onsets=sector_onsets)
            sector_mask=self.sectors.coherent_arcs(
                [(x*sx,y*sy,r*sx,arc) for x,y,r,arc in sector_arcs],aligned,captured,image.size,anchor,sector=True)
            for x,y,r in sector_onsets:
                cv2.circle(sector_mask,(round(x*sx),round(y*sy)),round(r*sx),255,cv2.FILLED)
            if early_evidence is not None:
                early_mask=cv2.bitwise_and(sector_mask,allowed)
                if early_mask.any():
                    early_evidence(WarningEvidence('sector',captured,early_mask),aligned)
            warning_regions(small_image,ring_allowed,small_background,small_walkable,
                early=True,rings=rings,scale=.5,ring_seeds=seeds,ring_only=True,
                ring_clear_before=clear_before,ring_onsets=onsets,
                ring_anchor=(image.width*self.anchor[0]/sx,image.height*self.anchor[1]/sy),ring_search=ring_search,ring_arcs=arcs,ring_recovery_before=recovery_before,ring_strong_onsets=strong_onsets,ring_preparation=ring_preparation)
            clear=((colour_distance(np.asarray(small_image),small_background)<25)&(small_allowed>0)&(warning_surface(small_walkable,.5)>0)).astype(np.uint8)*255
            # A faint first flash must not erase the clear-floor evidence needed
            # to recognize the stronger next frame. Every pixel still needs an
            # actual registered clear observation within the last quarter-second.
            self.rim_floor.append((captured,aligned.screen_to_map.copy(),clear))
            self.recovery_floor.append((captured,aligned.screen_to_map.copy(),clear))
            rings=[(x*sx,y*sy,r*sx,support,run) for x,y,r,support,run in rings]
            ring_mask=self.rings.observe(rings,aligned,captured,image.size,allowed,anchor,
                [(x*sx,y*sy,r*sx,arc) for x,y,r,arc in arcs])
            ring_mask=cv2.bitwise_or(ring_mask,sector_mask)
            onset_mask=self.onsets.observe([(x*sx,y*sy,r*sx) for x,y,r in onsets],aligned,captured,image.size,anchor,
                [(x*sx,y*sy,r*sx) for x,y,r in strong_onsets])
            ring_mask=cv2.bitwise_or(ring_mask,onset_mask)
            ring_mask=cv2.bitwise_and(ring_mask,allowed)
            observations=[('ring',captured)] if ring_mask.any() else []
            pieces=[WarningEvidence('ring',captured,ring_mask)] if observations else []
            # The worker may have finished a detailed rim during the quick
            # scan. Read it at the merge, retaining its own pose and timestamp.
            detailed=self.floor.latest_rings
            projected_rings=detailed.project(aligned,captured,image.size) if detailed is not None else None
            if projected_rings is not None:
                detailed_mask=cv2.bitwise_and(projected_rings[1],allowed)
                ring_mask=cv2.bitwise_or(ring_mask,detailed_mask)
                if detailed_mask.any():
                    observations.append(('ring',detailed.captured))
                    pieces.append(WarningEvidence('wide-ring',detailed.captured,detailed_mask))
            self.source_observations=tuple(dict.fromkeys(observations))
            self.evidence_masks=tuple(pieces)
            self.ring_candidates=len(rings);self.ring_confirmed=bool(ring_mask.any())
            if not floor_scan and self.executor is None:
                self.raw=ring_mask
                self.sources=['ring'] if self.ring_confirmed else []
                return ring_mask if self.ring_confirmed else None
            if self.executor is not None:
                if self.floor_future is not None and self.floor_future.done():
                    self.floor_result=self.floor_future.result()
                    self.floor_future=None
                if floor_scan and self.floor_future is None and not floor_submitted:
                    # Only one pending job per detector: no stale-frame backlog.
                    # The party-centred scan already searches partial circles
                    # every frame. Search the wider floor less often rather
                    # than duplicating that expensive work on every floor job.
                    context=((clear_before,(image.width*self.anchor[0]/sx,image.height*self.anchor[1]/sy),
                         [(x/sx,y/sy,r/sx) for x,y,r in self.rings.seeds(aligned,captured)],ring_preparation) if wide else None)
                    if wide:self.last_wide_ring_search=captured
                    self.floor_future=self.executor.submit(self.floor.observe,small_image,small_allowed,
                        small_background,small_walkable,aligned,captured,image.size,
                        context)
                projected=self.floor_result.project(aligned,captured,image.size) if self.floor_result else None
                floor_raw,floor_mask=projected if projected is not None else (np.zeros_like(allowed),np.zeros_like(allowed))
                self.raw=cv2.bitwise_or(floor_raw,ring_mask)
                floor_mask=cv2.bitwise_and(floor_mask,allowed)
                combined=cv2.bitwise_or(floor_mask,ring_mask)
                self.sources=(list(self.floor_result.sources) if projected is not None else [])+(['ring'] if self.ring_confirmed else [])
                if floor_mask.any():
                    observations.extend((source,self.floor_result.captured) for source in self.floor_result.sources)
                    pieces.append(WarningEvidence('floor',self.floor_result.captured,floor_mask))
                self.source_observations=tuple(dict.fromkeys(observations))
                self.evidence_masks=tuple(pieces)
                return combined if combined.any() else None
            result=self.floor.observe(small_image,small_allowed,small_background,small_walkable,
                                      aligned,captured,image.size)
            self.raw=cv2.bitwise_or(result.raw,ring_mask)
            self.sources=list(result.sources)+(['ring'] if self.ring_confirmed else [])
            combined=cv2.bitwise_and(cv2.bitwise_or(result.mask,ring_mask),allowed)
            floor_mask=cv2.bitwise_and(result.mask,allowed)
            if floor_mask.any():
                observations.extend((source,result.captured) for source in result.sources)
                pieces.append(WarningEvidence('floor',result.captured,floor_mask))
            self.source_observations=tuple(dict.fromkeys(observations))
            self.evidence_masks=tuple(pieces)
            return combined if combined.any() else None
        else:
            # Failure to register this frame does not invalidate an earlier
            # mapped clear observation. Keep its original pose, pixels and
            # source clock; the next accepted view still reprojects it and
            # applies the same quarter-second freshness and current HUD mask.
            self.recovery_outage_at=captured if self.recovery_floor else None
            self.rim_floor=deque((row for row in self.rim_floor
                if 0<=captured-row[0]<=.25),maxlen=5)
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
        confirmed=overlapping_floor_regions(mask,self.previous if fresh else None)
        self.previous, self.previous_at = mask, captured
        self.sources=['floor'] if confirmed.any() else []
        self.source_observations=tuple((source,captured) for source in self.sources)
        self.evidence_masks=(WarningEvidence('floor',captured,confirmed),) if self.sources else ()
        return confirmed if self.sources else None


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
    source_observations: tuple[tuple[str,float], ...] = ()


class WarningMemory:
    """Keep map-space evidence through flicker, never reuse screen coordinates."""
    def __init__(self):
        self.mask=None;self.matrix=None;self.seen=None;self.onset=None
        self.entries={};self.cache_key=None

    def observe(self,mask,view,captured,observed_at=None,evidence=None):
        if mask is None:return
        observed_at=captured if observed_at is None else observed_at
        pieces=(WarningEvidence('warning',observed_at,mask),) if evidence is None else evidence
        pieces=tuple(piece for piece in pieces if 0<=captured-piece.captured<=1.2 and piece.mask.any())
        if not pieces:return
        newest=max(piece.captured for piece in pieces)
        continuing=self.seen is not None and 0<=captured-self.seen<=1.2
        if not continuing:self.onset=min(piece.captured for piece in pieces)
        self.seen=max(self.seen,newest) if self.seen is not None else newest
        # Unregistered observations cannot support camera-corrected retention.
        if view is None:
            self.entries={};self.mask=None;self.matrix=None;self.cache_key=None
            return
        self.entries={key:entry for key,entry in self.entries.items() if captured-key[1]<=1.2}
        for piece in pieces:
            key=(piece.source,piece.captured)
            # Keep original registered pixels once. Reprojecting the same worker
            # result never adds a layer, resamples it, or extends its lifetime.
            if key in self.entries:continue
            x,y,w,h=cv2.boundingRect(piece.mask)
            self.entries[key]=(view.screen_to_map.copy(),(x,y),piece.mask[y:y+h,x:x+w].copy())
        # The scanner is capped at 40 checks/s and the wide search at 2/s. This
        # also bounds storage if a caller supplies abnormally dense timestamps.
        if len(self.entries)>128:
            keep=sorted(self.entries,key=lambda key:key[1])[-128:]
            self.entries={key:self.entries[key] for key in keep}
        self.project(view,captured,(mask.shape[1],mask.shape[0]))

    def project(self,view,captured,size):
        if view is None:return None
        # Age each source before union. A later unrelated warning must never
        # renew pixels from an older warning merely by sharing this memory.
        active=tuple(key for key in self.entries if 0<=captured-key[1]<=1.2)
        if not active:return None
        cache_key=(active,size,view.screen_to_map.tobytes())
        if cache_key==self.cache_key:return self.mask.copy()
        result=np.zeros((size[1],size[0]),np.uint8)
        inverse=None
        for key in active:
            matrix,(x,y),crop=self.entries[key];h,w=crop.shape
            if np.array_equal(matrix,view.screen_to_map):
                left,top=max(0,x),max(0,y);right,bottom=min(size[0],x+w),min(size[1],y+h)
                if left<right and top<bottom:
                    region=result[top:bottom,left:right]
                    cv2.bitwise_or(region,crop[top-y:bottom-y,left-x:right-x],dst=region)
                continue
            if inverse is None:inverse=cv2.invertAffineTransform(view.screen_to_map)
            transform=inverse@np.vstack((matrix,[0,0,1]))
            transform[:,2]+=transform[:,:2]@np.array([x,y])
            corners=np.array([[0,0],[w,0],[0,h],[w,h]])@transform[:,:2].T+transform[:,2]
            left,top=np.maximum(0,np.floor(corners.min(axis=0)-1)).astype(int)
            right,bottom=np.minimum(size,np.ceil(corners.max(axis=0)+1)).astype(int)
            if left>=right or top>=bottom:continue
            transform[:,2]-=[left,top]
            projected=cv2.warpAffine(crop,transform,(right-left,bottom-top),flags=cv2.INTER_NEAREST)
            region=result[top:bottom,left:right]
            cv2.bitwise_or(region,projected,dst=region)
        self.mask=result;self.matrix=view.screen_to_map.copy();self.cache_key=cache_key
        return result.copy()


@dataclass(frozen=True)
class AcceptedMapFrame:
    """An owned pose snapshot for one immutable normalized capture only."""
    image: Image.Image
    captured: float
    panel: tuple | None
    generation: int
    matrix: np.ndarray
    walkable: np.ndarray
    background: np.ndarray
    inliers: int
    error: float
    method: str
    points: np.ndarray | None

    @classmethod
    def from_view(cls,image,view,captured,panel,generation):
        def immutable(array):
            if array is None:return None
            array=np.asarray(array)
            # Bytes own the snapshot and prevent a consumer from re-enabling
            # writes. Neither the navigator nor detector owns these arrays.
            return np.frombuffer(array.tobytes(),dtype=array.dtype).reshape(array.shape)
        panel_key=tuple(panel) if panel is not None else None
        return cls(image,captured,panel_key,generation,immutable(view.screen_to_map),
            immutable(view.walkable),immutable(view.background),view.inliers,view.error,
            view.method,immutable(view.scenery_points))

    def view(self):
        # MapView itself is mutable; callers receive their own wrapper.
        return MapView(self.matrix,self.walkable,self.inliers,self.error,
                       self.background,self.method,self.points)


def recovery_capture_context(capture):
    """Identity only: never impose frame/normalization admission on fallback."""
    return (id(capture),id(getattr(capture,'clock',None)),
        id(getattr(capture,'connection',None)),id(getattr(capture,'fallback',None)),
        getattr(capture,'reconnections',None))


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
        self.early_publication = None
        self.published = threading.Event()
        self.warning_ready = threading.Event()
        self.memory = WarningMemory()
        self.go_at=go_at
        self.combat_at=None
        self.combat_frames=0
        self.last_warning_at=None
        self.timing_events=[]
        self.reference = None
        self.accepted_map_frame = None
        self.exact_map_hits = dict(before=0,after_failure=0)
        self.map_frames = 0
        self.map_rejections={}
        self.frames = self.hits = 0
        self.confirmation_counts={}
        self.last_source_observations={}
        self.first_at = self.last_at = None
        self.error = None
        self.health = CharacterHealth()
        self.health_readable_frames = 0
        self.thread = threading.Thread(target=self._run, daemon=True, name='Warning scan')
        self.thread.start()

    def set_reference(self,image,view,captured,panel=None,check_panel=False):
        if view is None or view.background is None:return
        with self.lock:
            if not check_panel:panel=self.panel
            if panel!=self.panel:return
            generation=getattr(self,'panel_generation',0)
            panel_key=tuple(panel) if panel is not None else None
        snapshot=AcceptedMapFrame.from_view(image,view,captured,panel_key,generation)
        with self.lock:
            current_panel=tuple(self.panel) if self.panel is not None else None
            if generation!=getattr(self,'panel_generation',0) or panel_key!=current_panel:return
            previous=getattr(self,'accepted_map_frame',None)
            if previous is None or captured>previous.captured:self.accepted_map_frame=snapshot
        # An accepted same-frame registration does not require enough points
        # to track a future frame. Publish it before trying to seed that track.
        reference=SceneryReference(image,snapshot.view(),captured,panel_key,reuse_points=True)
        if not reference.usable(12):return
        with self.lock:
            current_panel=tuple(self.panel) if self.panel is not None else None
            if generation==getattr(self,'panel_generation',0) and panel_key==current_panel:
                if isinstance(self.reference,SceneryReferences):self.reference.add(reference)
                else:self.reference=SceneryReferences(reference,self.reference)

    def exact_view(self,image,captured,panel,generation):
        """Do not project, refresh clocks, or enqueue a late pose as a new frame.

        Capture workers share normalized image identity under their read-only
        frame contract. Equal pixels in another image are insufficient. This
        only reuses the navigator's already accepted result for that capture;
        source freshness and map-anchor lifetimes remain with their owners.
        """
        with self.lock:
            snapshot=self.accepted_map_frame
            panel_key=tuple(panel) if panel is not None else None
            current_panel=tuple(self.panel) if self.panel is not None else None
            if (snapshot is None or self.stopped.is_set() or self.error is not None or
                    generation!=self.panel_generation or panel_key!=current_panel or
                    snapshot.generation!=generation or snapshot.panel!=panel_key or
                    snapshot.image is not image or snapshot.captured!=captured):return None
            return snapshot.view()

    def set_panel(self,panel):
        with self.lock:
            if panel==self.panel:return
            self._discard_early()
            self.panel=panel
            self.panel_generation+=1
            self.signal=None
            self.latest_sample=None
            self.latest_warning_sample=None
            self.accepted_map_frame=None
            # The worker owns temporal state. Registered history remains in map
            # coordinates across a HUD change; new masks exclude the new panel.
            # Discard old published samples, not the growing-rim observations.

    def sample(self,after=0.,max_age=.45):
        with self.lock:
            if not self._publication_readable():return None
            sample=self.latest_sample
            warning=getattr(self,'latest_warning_sample',None)
        # The newest registered frame already carries a camera-corrected copy
        # of an earlier flash. Prefer it over the older flash image so planning
        # retains the warning without spending the input freshness budget twice.
        if (sample is not None and sample.captured>after and
                time.monotonic()-sample.captured<=max_age and sample.view is not None and
                sample.mask is not None and sample.mask.any()):
            return sample
        # Preserve one unconsumed flash, together with its own registered view.
        # A later clear/off frame must not erase it before the runner sees it.
        # The same freshness bound applies; this is not a stale-frame queue.
        if warning is not None and warning.captured>after and time.monotonic()-warning.captured<=max_age:
            return warning
        if sample is None or sample.captured<=after or time.monotonic()-sample.captured>max_age:return None
        return sample

    def evidence(self,view,captured,size):
        with self.lock:
            if not self._publication_readable():return None,None
            mask=self.memory.project(view,captured,size)
            return mask,self.memory.onset if mask is not None else None

    def last_confirmation(self):
        """Source capture time, excluding projections and remembered flicker frames."""
        with self.lock:
            return self.memory.seen if self._publication_readable() else None

    def timing(self,enemies,warning,captured,warning_at=None):
        if enemies is not None:self.combat_frames=self.combat_frames+1 if enemies else 0
        if self.combat_at is None and self.combat_frames>=2:
            self.combat_at=captured
            offset=f'{captured-self.go_at:.2f}s after Go' if self.go_at is not None else 'Go time unavailable'
            self.timing_events.append(f'Combat timing: boss health display first confirmed ({offset}); this is an observed combat marker, not exact aggro time.')
        if warning:
            observed=captured if warning_at is None else warning_at
            if self.last_warning_at is None or observed-self.last_warning_at>3.5:
                offsets=[]
                if self.go_at is not None:offsets.append(f'{observed-self.go_at:.2f}s after Go')
                if self.combat_at is not None:offsets.append(f'{observed-self.combat_at:.2f}s after first boss health display')
                self.timing_events.append('Warning timing: first confirmed flash '+(', '.join(offsets) or 'without a combat-start marker')+'. Use observed timings to test the 25-second first-cast hypothesis; no timer-triggered movement.')
            self.last_warning_at=max(self.last_warning_at,observed) if self.last_warning_at is not None else observed

    def events(self):
        with self.lock:
            events=self.timing_events+self.health.drain();self.timing_events=[]
            return events

    def warning(self, after=0., max_age=.35):
        with self.lock:
            if not self._publication_readable():return None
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
                        exact_map_hits=dict(self.exact_map_hits),
                        map_rejections=dict(self.map_rejections),
                        health_readable_frames=self.health_readable_frames,
                        checks_per_second=round((self.frames-1)/elapsed, 1) if elapsed else 0,
                        error=self.error)

    def health_events(self):
        with self.lock:return self.health.drain()

    def _discard_early(self):
        """Called under the publication lock; restore only this pending update."""
        lease=getattr(self,'early_publication',None)
        if lease is None:return
        _,_,_,memory,previous=lease
        if self.memory is memory:
            memory.seen,memory.onset,memory.entries=previous
            memory.mask=None;memory.matrix=None;memory.cache_key=None
        self.early_publication=None
        self.signal=None;self.latest_sample=None;self.latest_warning_sample=None

    def _publication_readable(self):
        """Invalidate a pending sector even while its later circle work blocks."""
        stopped=getattr(self,'stopped',None)
        healthy=getattr(self,'error',None) is None and not (stopped is not None and stopped.is_set())
        lease=getattr(self,'early_publication',None)
        if lease is not None:
            context,generation,detector,memory,_=lease
            if (not healthy or generation!=self.panel_generation or detector is not self.detector or
                    memory is not self.memory or recovery_capture_context(self.capture)!=context):
                self._discard_early()
                return False
        return healthy

    def _publish_early(self,piece,view,native,image,captured,detector,memory,panel,generation,context):
        """Offer one independently confirmed sector while this frame finishes."""
        with self.lock:
            if (self.stopped.is_set() or self.error is not None or
                    detector is not self.detector or memory is not self.memory or
                    generation!=self.panel_generation or panel!=self.panel or
                    recovery_capture_context(self.capture)!=context or
                    not 0<=time.monotonic()-captured<=.45 or view is None or
                    piece.captured!=captured or piece.source!='sector' or
                    captured<=self.last_source_observations.get('ring',-float('inf'))):return None
            # The final combined ring mask has a different memory key, so its
            # additional geometry is still admitted without counting this
            # capture as a second independent observation.
            mask=np.frombuffer(piece.mask.tobytes(),dtype=piece.mask.dtype).reshape(piece.mask.shape)
            piece=WarningEvidence('sector',captured,mask)
            previous=(memory.seen,memory.onset,dict(memory.entries))
            memory.observe(mask,view,captured,captured,evidence=(piece,))
            self.early_publication=(context,generation,detector,memory,previous)
            observations=(('ring',captured),)
            self.last_source_observations['ring']=captured
            self.confirmation_counts['ring']=self.confirmation_counts.get('ring',0)+1
            self.hits+=1
            sample=ScanFrame(native,captured,image,mask,view,memory.onset,False,mask,observations)
            self.latest_sample=self.latest_warning_sample=sample
            self.signal=(native,captured,image,mask)
            self.timing(None,True,captured,captured)
            self.warning_ready.set();self.published.set()
            return sample

    def _run(self):
        last = 0.

        last_full = 0.
        last_telemetry = 0.
        had_warning = False
        generation=-1
        recovery_context=None
        try:
            while not self.stopped.is_set():
                started = time.monotonic()
                selected_context=recovery_capture_context(self.capture)
                frame=self.capture.latest(after=last)
                frames=[frame] if frame is not None else []
                for index,frame in enumerate(frames):
                    if self.stopped.is_set():break
                    native, captured = frame
                    full_scan=captured-last_full>=.15
                    if full_scan:last_full=captured
                    # Offer each fresh frame; the floor worker keeps at most one job.
                    floor_scan=True
                    image = normalized(native)
                    with self.lock:
                        detector,reference,memory=self.detector,self.reference,self.memory
                        current,panel=self.panel_generation,self.panel
                    frame_context=selected_context
                    if (generation!=current or frame_context!=recovery_context or
                            recovery_capture_context(self.capture)!=frame_context):
                        detector.recovery_floor.clear();detector.recovery_outage_at=None
                        recovery_context=frame_context
                    if generation!=current:
                        detector.panel=panel
                        detector.previous=None;detector.previous_at=None
                        generation=current
                    early_sample=None
                    def early_evidence(piece,view):
                        nonlocal early_sample
                        published=self._publish_early(piece,view,native,image,captured,
                            detector,memory,panel,current,frame_context)
                        if published is not None:early_sample=published
                    mask = detector.observe(image, captured, reference,floor_scan=floor_scan,ring_search=full_scan,
                        validated_view=lambda image,at,panel:self.exact_view(image,at,panel,current),
                        early_evidence=early_evidence)
                    last = captured
                    if recovery_capture_context(self.capture)!=frame_context:
                        detector.recovery_floor.clear();detector.recovery_outage_at=None
                        recovery_context=None
                        if early_sample is not None:
                            with self.lock:
                                self._discard_early()
                            continue
                        if detector.recovery_used:continue
                    with self.lock:
                        if (current!=self.panel_generation or self.stopped.is_set() or
                                self.error is not None or detector is not self.detector or memory is not self.memory or
                                early_sample is not None and (self.early_publication is None or
                                    not self._publication_readable())):continue
                        observations=(getattr(detector,'source_observations',
                            tuple((source,captured) for source in detector.sources)) if mask is not None else ())
                        observed_at=max((at for source,at in observations),default=None)
                        independent=[]
                        for source,at in sorted(set(observations),key=lambda item:item[1]):
                            if at>self.last_source_observations.get(source,-float('inf')):
                                independent.append((source,at));self.last_source_observations[source]=at
                        if observed_at is not None:
                            memory.observe(mask,detector.view,captured,observed_at,
                                           evidence=getattr(detector,'evidence_masks',None))
                        self.early_publication=None
                        retained=memory.project(detector.view,captured,image.size) if mask is None else None
                        if retained is not None:
                            retained=cv2.bitwise_and(retained,warning_observation_mask(image.size,panel))
                            if not retained.any():retained=None
                        active=mask if mask is not None else retained
                        self.latest_sample=ScanFrame(native,captured,image,active,
                            detector.view,memory.onset if active is not None else None,
                            active is not None and not (independent or early_sample is not None),detector.raw,observations)
                        if mask is not None:self.latest_warning_sample=self.latest_sample
                        self.frames += 1
                        self.map_frames += int(detector.map_aligned)
                        handoff=getattr(detector,'map_handoff',None)
                        if handoff is not None:self.exact_map_hits[handoff]+=1
                        if not detector.map_aligned:
                            reason=getattr(reference,'failure',None) if reference is not None else 'no-reference'
                            reason=reason or 'unmatched-scene'
                            self.map_rejections[reason]=self.map_rejections.get(reason,0)+1
                        if self.first_at is None: self.first_at = captured
                        self.last_at = captured
                        if mask is not None and detector is self.detector:
                            for source,at in independent:
                                self.confirmation_counts[source]=self.confirmation_counts.get(source,0)+1
                            self.hits += int(bool(independent) and early_sample is None)
                            self.signal = (native, captured, image, mask)
                            self.warning_ready.set()
                        self.published.set()
                    # Deliver confirmed danger before optional combat/health
                    # telemetry; those readings still belong to this same frame.
                    # Health/combat telemetry needs several samples per second,
                    # not one per warning scan. Always sample a new warning;
                    # skip redundant HUD work between those observations.
                    telemetry=full_scan and (captured-last_telemetry>=.2 or mask is not None and not had_warning)
                    health = read_health(image) if telemetry else None
                    enemies=boss_bar(image) if telemetry else None
                    if telemetry:last_telemetry=captured
                    had_warning=mask is not None
                    with self.lock:
                        if current==self.panel_generation:
                            self.timing(enemies,bool(independent) and early_sample is None,captured,observed_at)
                            if telemetry:self.health.observe(health,captured,warning=mask is not None)
                            self.health_readable_frames += int(health is not None)
                # Processing itself bounds the scan rate. Do not add another
                # Windows timer tick after a frame already took the full budget.
                # An idle feed still waits, so missing frames cannot busy-spin.
                self.stopped.wait(max(0 if frame is not None else .005, .025-(time.monotonic()-started)))
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
                self._discard_early()
                self.accepted_map_frame=None
                self.signal=None;self.latest_sample=None;self.latest_warning_sample=None

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=2)
        self.floor_executor.shutdown(wait=True,cancel_futures=True)
        with self.lock:
            self._discard_early()
            pending=self.detector.floor_future
            if pending is not None and pending.done() and not pending.cancelled() and pending.exception() is not None:
                self.error=self.error or f'Floor warning worker: {pending.exception()}'
            self.signal = None
            self.latest_sample = None
            self.latest_warning_sample = None
            self.accepted_map_frame=None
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
        # The caller may already have registered the Go/approach frame. Keep
        # that search hint; every result still matches fresh scenery. A panel
        # change also keeps the search hint: closing a HUD does not teleport
        # the camera. locate() rechecks the new mask and current scenery.
        last=0.;generation=0
        try:
            while not self.stopped.is_set():
                started=time.monotonic()
                frame=self.capture.latest(after=last)
                if frame is not None:
                    native,captured=frame;image=normalized(native)
                    with self.lock:panel,current=self.panel,self.generation
                    if current!=generation:generation=current
                    # The scanner follows short camera steps more frequently.
                    # Its fresh pose may guide the next asset search, but may
                    # not renew the absolute map anchor or publish a new view.
                    sample=self.scanner.sample(max_age=.35)
                    if isinstance(sample,ScanFrame) and sample.view is not None and 0<=captured-sample.captured<=.35:
                        self.navigator.hint=sample.view.screen_to_map.copy()
                        self.navigator.hint_at=sample.captured
                    view=self.navigator.locate(image,panel,prefer_recent=True,prefer_features=True)
                    self.attempts+=1;self.matches+=int(view is not None)
                    with self.lock:
                        if current==self.generation and not self.stopped.is_set():
                            self.scanner.set_reference(image,view,captured,panel,check_panel=True)
                    last=captured
                self.stopped.wait(max(.01,.25-(time.monotonic()-started)))
        except Exception as exc:self.error=str(exc)

    def stats(self):return dict(attempts=self.attempts,matches=self.matches,error=self.error)

    def close(self):self.stopped.set();self.thread.join(timeout=3)
