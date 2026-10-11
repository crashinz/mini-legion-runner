"""Read explicit dungeon labels; never infer mode from missing loot or text."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image

from .config import assets
from .vision import matches


@dataclass(frozen=True)
class DungeonModeEvidence:
    family: str
    mode: str
    score: float
    mean_pixel_error: float


@lru_cache(maxsize=2)
def _label(mode):
    return Image.open(assets()/'dungeon-mode'/f'moonclaw-{mode}.png').convert('RGB')


def dungeon_mode_evidence(image):
    """Return explicit Moonclaw normal/Hero evidence on a normalized frame.

    Each template contains the complete rendered label, including its layout.
    An absent Hero suffix alone cannot authorize normal mode. Other dungeon
    names, covered labels and conflicting matches remain unknown.
    """
    if image.width != 780 or not 1300 <= image.height <= 1450:
        return None
    found=[]
    for mode in ('normal','hero'):
        label=_label(mode)
        for hit in matches(image,label,(.70,.23,.98,.272),.93,scales=(.97,1.,1.03)):
            left,top=round(hit.x-hit.width/2),round(hit.y-hit.height/2)
            actual=np.asarray(image.crop((left,top,left+hit.width,top+hit.height)).convert('RGB'),dtype=np.int16)
            expected=np.asarray(label.resize((hit.width,hit.height)),dtype=np.int16)
            error=float(np.abs(actual-expected).mean())
            # Correlation is invariant to uniform dimming; an explicit visible
            # label also needs its ordinary pixel brightness and colours.
            if error<=18:
                found.append(DungeonModeEvidence('f1004',mode,float(hit.score),error))
    if len({item.mode for item in found}) != 1:
        return None
    return max(found,key=lambda item:item.score)


def detect_dungeon_mode(image):
    """Return (map family, 'normal' or 'hero'), or None without mutation."""
    evidence=dungeon_mode_evidence(image)
    return (evidence.family,evidence.mode) if evidence else None
