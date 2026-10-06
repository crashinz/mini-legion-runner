"""Recognize the DG Goal controls and use health bars only to request skull checks."""
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image
from .config import assets
from .vision import TemplateLocator


@lru_cache(maxsize=3)
def template(name):
    return Image.open(assets()/'combat'/f'{name}.png').convert('RGB')


@lru_cache(maxsize=32)
def control_locator(panel,kind):
    if kind=='leave':return TemplateLocator(template(kind),(0,0,.16,.12),.86)
    if kind=='collapse':
        _,top,right,_=panel
        box=(max(0,right-.09),max(0,top-.08),min(1,right+.04),top+.025)
    else:box=(0,.48,.18,.73)
    return TemplateLocator(template(kind),box,.88)


def control(image,panel,kind):
    return control_locator(tuple(panel),kind).locate(image)


def dungeon_visible(image):
    return control_locator((),'leave').locate(image) is not None


def enemy_bars(image):
    w,h=image.size
    rgb=np.asarray(image.crop((round(w*.16),round(h*.26),round(w*.77),round(h*.76))),dtype=np.int16)
    r,g,b=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
    mask=((r>150)&(r-g>65)&(r-b>55)).astype(np.uint8)*255
    # Only flat horizontal in-world bars; reject filled warning regions and text.
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((2,22),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(mask)
    return sum(25<=bw<=140 and 2<=bh<=10 and area/(bw*bh)>.7 for x,y,bw,bh,area in stats[1:])


def boss_bar(image):
    """The large red target-health strip above the playfield, separate from names."""
    w,h=image.size
    rgb=np.asarray(image.crop((round(w*.135),round(h*.116),round(w*.68),round(h*.142))),dtype=np.int16)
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
        self.boss_seen=False

    def update(self,enemies,now,boss=None):
        if boss is not None:
            self.boss_seen=self.boss_seen or bool(boss)
            # Red resources, equipment and scenery can resemble small enemy
            # bars. Once the top boss bar was seen, its sustained disappearance
            # must allow a skull inspection even if those red objects remain.
            # Opening the list never establishes defeat; the runner still needs
            # two independent skull checks before advancing.
            if self.boss_seen:enemies=bool(boss)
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
        if not hidden:self.boss_seen=False
