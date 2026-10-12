"""Independent floor/fragment evidence, evaluated without delaying rim tracking."""
from dataclasses import dataclass
import cv2
import numpy as np

from .avoidance import warning_regions, colour_distance


def overlapping_floor_regions(current,previous):
    """Confirm only current components supported by the preceding observation."""
    if not current.any() or previous is None or not previous.any():return np.zeros_like(current)
    if np.array_equal(current,previous):return current
    count,labels=cv2.connectedComponents(current)
    supported=np.zeros(count,np.uint8)
    supported[np.unique(labels[previous>0])]=255
    supported[0]=0
    return supported[labels]


def remove_target_ovals(mask,image):
    """Reject compact filled target ellipses, not partial or circular warning rims."""
    rgb=np.asarray(image);r,g,b=rgb.transpose(2,0,1)
    target=(r>160)&(g<65)&(b<110)
    result=mask.copy();n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    scale=image.width/780
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if not (60*scale<=w<=240*scale and 15*scale<=h<=100*scale and w/h>=1.8 and area>=w*h*.55):continue
        component=labels[y:y+h,x:x+w]==i
        if np.count_nonzero(target[y:y+h,x:x+w]&component)>=area*.1:
            result[y:y+h,x:x+w][component]=0
    return result


@dataclass
class FloorResult:
    captured: float
    view: object
    raw: np.ndarray
    mask: np.ndarray
    sources: tuple

    def __post_init__(self):
        self.empty=not(self.raw.any() or self.mask.any())

    def project(self,view,captured,size):
        if self.view is None or view is None or not 0<=captured-self.captured<=.3:
            return None
        if self.raw.shape==(size[1],size[0]) and (self.empty or np.array_equal(self.view.screen_to_map,view.screen_to_map)):
            return self.raw,self.mask
        transform=np.linalg.inv(np.vstack((view.screen_to_map,[0,0,1])))@np.vstack((self.view.screen_to_map,[0,0,1]))
        return (cv2.warpAffine(self.raw,transform[:2],size,flags=cv2.INTER_NEAREST),
                cv2.warpAffine(self.mask,transform[:2],size,flags=cv2.INTER_NEAREST))


class FloorEvidence:
    """One worker owns this temporal state; results contain the frame's map pose."""
    def __init__(self):
        # Local import avoids coupling the scanner's thread lifecycle to this module.
        from .warning_scan import PartialWarnings, GrowingRings, RimOnsets
        self.partials=PartialWarnings()
        self.rings=GrowingRings()
        self.onsets=RimOnsets()
        self.previous=None
        self.latest_rings=None
        self.clear_history=[]

    def new_floor_flash(self,partial,image,background,walkable,allowed,view,captured):
        """A broad tint appearing on recently observed clear mapped floor."""
        rgb=np.asarray(image);size=image.size
        clear=((colour_distance(rgb,background)<18)&
               (np.abs(rgb[:,:,1].astype(np.int16)-background[:,:,1])<10)&
               (walkable>0)&(allowed>0)).astype(np.uint8)*255
        history=[row for row in self.clear_history if .025<=captured-row[0]<=.3]
        self.clear_history=(history+[(captured,view.screen_to_map.copy(),clear)])[-4:]
        if not history or not partial.any():return np.zeros_like(partial)
        prior=np.zeros_like(partial)
        for at,matrix,old in history:
            if np.array_equal(matrix,view.screen_to_map):
                prior=cv2.bitwise_or(prior,old);continue
            transform=cv2.invertAffineTransform(view.screen_to_map)@np.vstack((matrix,[0,0,1]))
            # These images are half-size; poses are expressed in full pixels.
            transform[:,2]*=.5
            prior=cv2.bitwise_or(prior,cv2.warpAffine(old,transform,size,flags=cv2.INTER_NEAREST))
        result=np.zeros_like(partial)
        count,labels,stats,_=cv2.connectedComponentsWithStats(partial)
        for i,(x,y,w,h,area) in enumerate(stats[1:],1):
            if area<1000 or w<35 or h<30:continue
            component=(labels==i).astype(np.uint8)*255
            if np.count_nonzero(cv2.bitwise_and(component,prior))<area*.9:continue
            shell=cv2.subtract(cv2.dilate(component,np.ones((11,11),np.uint8)),
                               cv2.dilate(component,np.ones((3,3),np.uint8)))
            shell=cv2.bitwise_and(shell,allowed)
            shell_area=np.count_nonzero(shell)
            if shell_area<100 or np.count_nonzero(cv2.bitwise_and(shell,clear))<shell_area*.2:continue
            result=cv2.bitwise_or(result,component)
        return result

    def observe(self,image,allowed,background,walkable,view,captured,size,ring_context=None):
        if ring_context is not None:
            # Publish circles before the more expensive filled-floor checks.
            # This immutable result is safe for the scanner to read while this
            # worker continues; it still carries its original capture time.
            self.latest_rings=self.search_rings(image,allowed,background,walkable,view,captured,size,ring_context)
        partials=[]
        raw=warning_regions(image,allowed,background,walkable,early=True,scale=.5,partials=partials)
        raw=remove_target_ovals(raw,image)
        raw=cv2.resize(raw,size,interpolation=cv2.INTER_NEAREST)
        partial=partials[0] if partials else np.zeros_like(allowed)
        partial=remove_target_ovals(partial,image)
        onset=self.new_floor_flash(partial,image,background,walkable,allowed,view,captured)
        onset=cv2.resize(onset,size,interpolation=cv2.INTER_NEAREST)
        partial=cv2.resize(partial,size,interpolation=cv2.INTER_NEAREST)
        fragment=self.partials.observe(partial,view,captured)
        projected=self.previous.project(view,captured,size) if self.previous is not None else None
        fresh=self.previous is not None and .025<=captured-self.previous.captured<=.3
        confirmed=overlapping_floor_regions(raw,projected[0] if fresh and projected is not None else None)
        mask=cv2.bitwise_or(cv2.bitwise_or(confirmed,fragment),onset)
        result=FloorResult(captured,view,cv2.bitwise_or(raw,fragment),mask,
                           tuple(name for name,active in [('floor',bool(confirmed.any())),('fragment',bool(fragment.any())),('onset',bool(onset.any()))] if active))
        # Raw floor evidence, excluding already confirmed fragments, owns the next
        # floor comparison. Camera motion is corrected before comparing footprints.
        self.previous=FloorResult(captured,view,raw,mask,())
        return result

    def search_rings(self,image,allowed,background,walkable,view,captured,size,context):
        clear_before,anchor,proposals=context[:3]
        preparation=context[3] if len(context)>3 else None
        sx,sy=size[0]/image.width,size[1]/image.height
        seeds=[(x/sx,y/sy,r/sx) for x,y,r in self.rings.seeds(view,captured)]
        seeds.extend(proposals)
        seeds.extend((*anchor,r/sx) for r in (55,90,125,160))
        rings=[];onsets=[];strong_onsets=[]
        warning_regions(image,allowed,background,walkable,early=True,scale=.5,
            rings=rings,ring_seeds=seeds,ring_only=True,ring_clear_before=clear_before,
            ring_onsets=onsets,ring_anchor=anchor,ring_strong_onsets=strong_onsets,ring_preparation=preparation)
        full_allowed=cv2.resize(allowed,size,interpolation=cv2.INTER_NEAREST)
        full_rings=[(x*sx,y*sy,r*sx,n,run) for x,y,r,n,run in rings]
        mask=self.rings.observe(full_rings,view,captured,size,full_allowed,np.array(anchor)*[sx,sy])
        mask=cv2.bitwise_or(mask,self.onsets.observe([(x*sx,y*sy,r*sx) for x,y,r in onsets],view,captured,size,np.array(anchor)*[sx,sy],
            [(x*sx,y*sy,r*sx) for x,y,r in strong_onsets]))
        mask=cv2.bitwise_and(mask,full_allowed)
        return FloorResult(captured,view,mask,mask,('ring',) if mask.any() else ())
