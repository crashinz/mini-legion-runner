"""Optional approach stop. Landmarks are observations, not boss aggro radii."""
from functools import lru_cache
import json
import math
import cv2
import numpy as np
from .config import assets
from .navigation import map_family
from .avoidance import world_mask
from .combat_panel import template


@lru_cache(maxsize=1)
def landmarks():
    return json.loads((assets()/'navigation'/'boss-landmarks.json').read_text(encoding='utf8'))['maps']


def encounter_point(config,index):
    family=map_family(config.get('catalog_id',''))
    custom=config.get('boss_landmarks',{}).get(family,{}).get(str(index))
    if custom is not None:
        if len(custom)==2 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in custom):return np.array(custom)*60+30
        return None
    rows=landmarks().get(family,[])
    return np.array(rows[index])*60+30 if 0<=index<len(rows) else None


def staging_point(navigator,cell):
    """Permit at most one diagonal cell of adjustment beside a map boundary."""
    if not isinstance(cell,(list,tuple)) or len(cell)!=2 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in cell):return None
    x,y=map(round,cell);h,w=navigator.grid.shape
    candidates=[]
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            if 0<=x+dx<w and 0<=y+dy<h and navigator.grid[y+dy,x+dx]:
                candidates.append((dx*dx+dy*dy,x+dx,y+dy))
    if not candidates:return None
    _,x,y=min(candidates)
    return (np.array([x,y])+.5)*navigator.cell_size


def near_staging(point,stop,landmark=None):
    """Take over near the stop, or before Go passes it on a different route."""
    point,stop=np.asarray(point),np.asarray(stop)
    if np.linalg.norm(point-stop)<=300:return True
    return bool(landmark is not None and
                np.linalg.norm(point-landmark)<=np.linalg.norm(stop-landmark)+180)


def friendly_pet_bar(rgb,x,y,width):
    """Recognize the pet badge plus its name, tied to this specific HP bar.

    Followers use red HP outside PvP in HeadFollower.updateHpColor. HP numbers
    and white names are also used by monsters, so neither is sufficient alone.
    Requiring both cues avoids hiding a nearby enemy behind an unrelated pet.
    """
    h,w=rgb.shape[:2]
    badge=rgb[max(0,y-29):min(h,y+25),max(0,x-44):min(w,x+5)]
    center=x+width/2
    name=rgb[max(0,y-86):max(0,y-25),max(0,round(center-110)):min(w,round(center+110))]
    def match(area,target,threshold,white=False):
        if not area.size:return False
        if white:area=(area.min(axis=2)>170).astype(np.uint8)*255
        for scale in (.9,.95,1.,1.05,1.1):
            tw,th=round(target.width*scale),round(target.height*scale)
            if tw>area.shape[1] or th>area.shape[0]:continue
            pixels=np.asarray(target.resize((tw,th)))
            if white:pixels=(pixels.min(axis=2)>170).astype(np.uint8)*255
            if cv2.minMaxLoc(cv2.matchTemplate(area,pixels,cv2.TM_CCOEFF_NORMED))[1]>=threshold:return True
        return False
    return (match(badge,template('friendly-pet-paw'),.83) and
            match(name,template('black-leopard-name'),.80,white=True))


def enemy_bars(image,panel,details=None):
    """Count framed red HP bars, never red warning areas or character bodies.

    Recognized friendly pet bars are excluded. Unclear or unfamiliar badges
    still count, rather than treating an ambiguous bar as defeated enemies.
    """
    rgb=np.asarray(image.convert('RGB'));r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    red=((r>105)&(r>g*1.55)&(r>b*1.4)&(g<125)).astype(np.uint8)*255
    allowed=world_mask(image.size,panel);red[allowed==0]=0
    red=cv2.morphologyEx(red,cv2.MORPH_OPEN,np.ones((2,5),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(red)
    count=0;pets=0;h,w=red.shape;dark=rgb.max(axis=2)<85
    for x,y,bw,bh,area in stats[1:]:
        if not (20<=bw<=170 and 2<=bh<=10 and bw/bh>=5 and area>=bw*bh*.65):continue
        if x<2 or y<3 or x+bw+2>=w or y+bh+3>=h:continue
        top=dark[y-3:y,x:x+bw].mean(axis=1).max()
        bottom=dark[y+bh:y+bh+3,x:x+bw].mean(axis=1).max()
        if top>.7 and bottom>.7:
            if friendly_pet_bar(rgb,x,y,bw):pets+=1
            else:count+=1
    if details is not None:details.update(enemies=count,friendly_pets=pets)
    return count


class MobClearance:
    def __init__(self,landmark,distance=720,settle=8,quiet=3):
        self.landmark=np.array(landmark);self.distance=distance
        self.settle,self.quiet=settle,quiet
        self.state='approach';self.previous=None;self.hold=None
        self.stopped_at=None;self.clear_since=None;self.last_input=-math.inf

    def travel_to(self,point):
        self.hold=np.array(point);self.state='travel'

    def update(self,point,now,enemies,boss=False):
        if boss:self.state='engaged';return self.state
        if point is None:
            self.clear_since=None
            return self.state
        point=np.array(point);distance=np.linalg.norm(point-self.landmark)
        if self.state=='travel':
            if np.linalg.norm(point-self.hold)<=75:self.state='stop'
            else:return 'return'
        elif self.state=='approach':
            if distance<=self.distance:
                if self.previous is None or now-self.previous[0]>1.5:
                    self.state='too-close';return self.state
                at,previous=self.previous
                if np.linalg.norm(previous-self.landmark)<self.distance:
                    self.state='too-close';return self.state
                self.hold=previous.copy();self.state='stop'
            else:self.previous=(now,point.copy())
        elif self.state=='settle':
            if np.linalg.norm(point-self.hold)>180:
                self.clear_since=None;return 'return'
            if enemies:self.clear_since=None
            elif self.clear_since is None:self.clear_since=now
            if now-self.stopped_at>=self.settle and self.clear_since is not None and now-self.clear_since>=self.quiet:
                self.state='cleared'
        return self.state

    def input_stopped(self,now):
        self.state='settle';self.stopped_at=now;self.clear_since=None;self.last_input=now
