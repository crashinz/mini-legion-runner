"""Read quantities beside recognized quest reward icons; never read wallet balances."""
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from .config import assets
from .vision import matches

KEYS=('rep','bound_gold','blue_crystals')
# Quantity box relative to the center of each icon crop, in normalized pixels.
OFFSETS={'bound_gold':(-33,22,46,43),'rep':(-32,13,47,34),
         'blue_crystals':(-35,23,43,44)}


@lru_cache(maxsize=3)
def icon(key):return Image.open(assets()/'quests'/'rewards'/f'{key}.png').convert('RGB')


@lru_cache(maxsize=1)
def digits():
    with np.load(assets()/'quests'/'rewards'/'digits.npz',allow_pickle=False) as data:
        return data['labels'],data['ratios'],data['masks']


def number(image):
    rgb=np.asarray(image.convert('RGB'),dtype=np.int16)
    mask=((rgb.min(axis=2)>175)&(rgb.max(axis=2)-rgb.min(axis=2)<55)).astype(np.uint8)*255
    _,components,stats,_=cv2.connectedComponentsWithStats(mask)
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<8 or h<9:mask[components==i]=0
    cols=np.flatnonzero(mask.any(axis=0))
    if not len(cols):return None
    groups=np.split(cols,np.where(np.diff(cols)>1)[0]+1)
    if len(groups)>6:return None
    labels,ratios,templates=digits();text=''
    for columns in groups:
        part=mask[:,columns[0]:columns[-1]+1]
        ys=np.flatnonzero(part.any(axis=1));part=part[ys[0]:ys[-1]+1]
        h,w=part.shape
        if not 9<=h<=20 or not 3<=w<=19:return None
        sample=cv2.resize(part,(16,20),interpolation=cv2.INTER_AREA).astype(np.float32)/255
        scores=2*np.minimum(templates,sample).sum(axis=(1,2))/(templates.sum(axis=(1,2))+sample.sum())
        scores[np.abs(ratios-w/h)>.22]=0
        candidates=sorted(((float(scores[labels==c].max()),c) for c in '0123456789'),reverse=True)
        if candidates[0][0]<.80 or candidates[0][0]-candidates[1][0]<.035:return None
        text+=candidates[0][1]
    value=int(text)
    return value if str(value)==text and 0<value<=1000000 else None


def read_rewards(image):
    """Call only on a verified GRATZ screen. Unknown/missing icons stay unknown."""
    result=dict.fromkeys(KEYS)
    for key in KEYS:
        hits=matches(image,icon(key),(.12,.35,.88,.57),.88,scales=(.95,1,1.05))
        # Duplicate types or ambiguous matches must not silently lose a stack.
        if len(hits)!=1:continue
        hit=hits[0];scale=hit.width/icon(key).width
        box=tuple(round((hit.x if i%2==0 else hit.y)+v*scale) for i,v in enumerate(OFFSETS[key]))
        quantity=image.crop(box)
        if scale!=1:quantity=quantity.resize((round(quantity.width/scale),round(quantity.height/scale)))
        result[key]=number(quantity)
    return result


class RewardReadings:
    """Require consecutive agreement per currency within one turn-in."""
    def __init__(self):
        self.pending=dict.fromkeys(KEYS);self.stable=dict.fromkeys(KEYS)

    def observe(self,reading):
        for key in KEYS:
            value=reading.get(key)
            if value is not None:
                self.stable[key]=value if self.pending[key]==value else None
            self.pending[key]=value

    def totals(self):return dict(self.stable)
