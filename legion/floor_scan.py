"""Independent floor/fragment evidence, evaluated without delaying rim tracking."""
from dataclasses import dataclass
import cv2
import numpy as np

from .avoidance import warning_regions


@dataclass
class FloorResult:
    captured: float
    view: object
    raw: np.ndarray
    mask: np.ndarray
    sources: tuple

    def project(self,view,captured,size):
        if self.view is None or view is None or not 0<=captured-self.captured<=.3:
            return None
        transform=np.linalg.inv(np.vstack((view.screen_to_map,[0,0,1])))@np.vstack((self.view.screen_to_map,[0,0,1]))
        return (cv2.warpAffine(self.raw,transform[:2],size,flags=cv2.INTER_NEAREST),
                cv2.warpAffine(self.mask,transform[:2],size,flags=cv2.INTER_NEAREST))


class FloorEvidence:
    """One worker owns this temporal state; results contain the frame's map pose."""
    def __init__(self):
        # Local import avoids coupling the scanner's thread lifecycle to this module.
        from .warning_scan import PartialWarnings
        self.partials=PartialWarnings()
        self.previous=None

    def observe(self,image,allowed,background,walkable,view,captured,size):
        partials=[]
        raw=warning_regions(image,allowed,background,walkable,early=True,scale=.5,partials=partials)
        raw=cv2.resize(raw,size,interpolation=cv2.INTER_NEAREST)
        partial=partials[0] if partials else np.zeros_like(allowed)
        partial=cv2.resize(partial,size,interpolation=cv2.INTER_NEAREST)
        fragment=self.partials.observe(partial,view,captured)
        projected=self.previous.project(view,captured,size) if self.previous is not None else None
        fresh=self.previous is not None and .025<=captured-self.previous.captured<=.3
        confirmed=fresh and projected is not None and bool(cv2.bitwise_and(raw,projected[0]).any())
        mask=cv2.bitwise_or(raw if confirmed else np.zeros_like(raw),fragment)
        result=FloorResult(captured,view,cv2.bitwise_or(raw,fragment),mask,
                           tuple(name for name,active in [('floor',confirmed),('fragment',bool(fragment.any()))] if active))
        # Raw floor evidence, excluding already confirmed fragments, owns the next
        # floor comparison. Camera motion is corrected before comparing footprints.
        self.previous=FloorResult(captured,view,raw,mask,())
        return result
