"""Read explicit dungeon labels; never infer mode from missing loot or text."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import cv2
from PIL import Image

from .config import assets
from .vision import matches


@dataclass(frozen=True)
class DungeonModeEvidence:
    family: str
    mode: str
    score: float
    mean_pixel_error: float


@dataclass(frozen=True)
class SharedRewardEvidence:
    family: str
    score: float
    mean_pixel_error: float


@lru_cache(maxsize=3)
def _label(mode):
    return Image.open(assets()/'dungeon-mode'/f'moonclaw-{mode}.png').convert('RGB')


def _visible_matches(image,label,box,threshold=.93):
    for hit in matches(image,label,box,threshold,scales=(.97,1.,1.03)):
        left,top=round(hit.x-hit.width/2),round(hit.y-hit.height/2)
        actual=np.asarray(image.crop((left,top,left+hit.width,top+hit.height)).convert('RGB'),dtype=np.int16)
        expected=np.asarray(label.resize((hit.width,hit.height)),dtype=np.int16)
        error=float(np.abs(actual-expected).mean())
        # Correlation alone also matches a uniformly dimmed modal background.
        if error<=18:yield hit,error


def dungeon_mode_evidence(image):
    """Return explicit Moonclaw normal/Hero evidence on a normalized frame.

    Each template contains the complete rendered label, including its layout.
    An absent Hero suffix alone cannot authorize normal mode. Other dungeon
    names, covered labels and conflicting matches remain unknown.
    """
    if image.width != 780 or not 1300 <= image.height <= 1450:
        return None
    found=[]
    for mode,variant in (('normal','normal'),('hero','hero'),('hero','hero-native')):
        for hit,error in _visible_matches(image,_label(variant),(.70,.23,.98,.272)):
            found.append(DungeonModeEvidence('f1004',mode,float(hit.score),error))
    if len({item.mode for item in found}) != 1:
        return None
    return max(found,key=lambda item:item.score)


def detect_dungeon_mode(image):
    """Return (map family, 'normal' or 'hero'), or None without mutation."""
    evidence=dungeon_mode_evidence(image)
    return (evidence.family,evidence.mode) if evidence else None


@lru_cache(maxsize=1)
def _shared_chest():
    return Image.open(assets()/'dungeon-mode'/'shared-chest-native.png').convert('RGBA')


def shared_reward_evidence(image):
    """Recognize Moonclaw's shared reward affordance, not party composition.

    The complete Moonclaw word and the fixed HUD chest must both be visible.
    This can survive an unreadable Hero suffix; it cannot infer a dungeon from
    party bars, an absent suffix, a ground chest, or a dimmed reward screen.
    """
    if image.width!=780 or not 1300<=image.height<=1450:return None
    names=[_label('normal')]
    names.extend(_label(variant).crop((4,0,86,27)) for variant in ('hero','hero-native'))
    if not any(next(_visible_matches(image,name,(.70,.23,.98,.272)),None) for name in names):
        return None
    template=_shared_chest()
    x0,y0,x1,y1=round(image.width*.02),round(image.height*.42),round(image.width*.16),round(image.height*.52)
    search=np.asarray(image.crop((x0,y0,x1,y1)).convert('RGB'))
    best=None
    for scale in (.97,1.,1.03):
        scaled=template.resize((round(template.width*scale),round(template.height*scale)))
        rgba=np.asarray(scaled);target=rgba[:,:,:3].copy();mask=(rgba[:,:,3]==255).astype(np.uint8)*255
        scores=cv2.matchTemplate(search,target,cv2.TM_CCORR_NORMED,mask=mask)
        scores[~np.isfinite(scores)]=-1
        _,score,_,(x,y)=cv2.minMaxLoc(scores)
        actual=search[y:y+target.shape[0],x:x+target.shape[1]].astype(np.int16)
        error=float(np.abs(actual-target.astype(np.int16))[mask!=0].mean())
        if score>=.97 and error<=18:
            item=SharedRewardEvidence('f1004',float(score),error)
            if best is None or item.score>best.score:best=item
    return best
