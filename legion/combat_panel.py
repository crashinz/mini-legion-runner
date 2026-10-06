"""Recognize the DG Goal controls and use health bars only to request skull checks."""
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image
from .config import assets
from .vision import matches


@lru_cache(maxsize=3)
def template(name):
    return Image.open(assets()/'combat'/f'{name}.png').convert('RGB')


def control(image,panel,kind):
    if kind=='collapse':
        _,top,right,_=panel
        box=(max(0,right-.09),max(0,top-.08),min(1,right+.04),top+.025)
    else:box=(0,.48,.18,.73)
    hits=matches(image,template(kind),box,.88,scales=(.95,1,1.05))
    return max(hits,key=lambda hit:hit.score) if hits else None


def dungeon_visible(image):
    return bool(matches(image,template('leave'),(0,0,.16,.12),.86,scales=(.95,1,1.05)))


def enemy_bars(image):
    rgb=np.asarray(image,dtype=np.int16);r,g,b=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
    mask=((r>150)&(r-g>65)&(r-b>55)).astype(np.uint8)*255
    h,w=mask.shape
    mask[:round(h*.26)]=0;mask[round(h*.76):]=0
    mask[:,:round(w*.16)]=0;mask[:,round(w*.77):]=0
    # Only flat horizontal in-world bars; reject filled warning regions and text.
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((2,22),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(mask)
    return sum(25<=bw<=140 and 2<=bh<=10 and area/(bw*bh)>.7 for x,y,bw,bh,area in stats[1:])


def boss_bar(image):
    """The large red target-health strip above the playfield, separate from names."""
    rgb=np.asarray(image,dtype=np.int16)
    h,w=rgb.shape[:2]
    rgb=rgb[round(h*.116):round(h*.142),round(w*.135):round(w*.68)]
    r,g,b=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
    mask=((r>140)&(r-g>65)&(r-b>55)).astype(np.uint8)*255
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((4,24),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(mask)
    return any(bw>=24 and bh>=4 and area/(bw*bh)>.7 for x,y,bw,bh,area in stats[1:])


class PanelPolicy:
    def __init__(self):
        self.hidden=False
        self.changed_at=-float('inf')
        self.absent_since=None
        self.present_frames=0

    def update(self,enemies,now):
        if enemies:
            self.absent_since=None;self.present_frames+=1
        else:
            self.present_frames=0
            if self.absent_since is None:self.absent_since=now
        if self.hidden:
            if self.absent_since is not None and now-self.absent_since>=1.5:
                return 'expand'
        elif self.present_frames>=2 and now-self.changed_at>=2:
            return 'collapse'
        return None

    def changed(self,hidden,now):
        self.hidden=hidden;self.changed_at=now
        self.absent_since=None;self.present_frames=0
