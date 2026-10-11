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


def clearance_timing(config,index):
    """Arrival minimum and continuous quiet period for this optional stop."""
    family=map_family(config.get('catalog_id',''))
    stop=config.get('mob_stops',{}).get(family,{}).get(str(index))
    if family=='f1004' and index==4 and isinstance(stop,(list,tuple)) and tuple(stop)==(106,58):
        # Caluso's recorded stop had a late pack nine seconds after arrival,
        # following a 4.5-second lull. These waits apply only to that location.
        return 25,10
    return 8,5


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


APPROACH_LOOKAHEAD = .8


def approaching_staging(point,previous,now,stop,landmark=None):
    """Cancel Go before its next second of travel crosses the handoff margin."""
    if near_staging(point,stop,landmark):return True
    if previous is None:return False
    then,old=previous;gap=now-then
    if not .05<=gap<=1.5:return False
    velocity=(np.asarray(point)-old)/gap
    speed=np.linalg.norm(velocity)
    if not 0<speed<=1200:return False
    return near_staging(np.asarray(point)+velocity*APPROACH_LOOKAHEAD,stop,landmark)


class GoApproach:
    """Measure Go over its lookahead span, not one quantized minimap tick."""
    def __init__(self):self.previous=None

    def near(self,point,captured,stop,landmark=None):
        # Coordinates advance in 60px cells. Consecutive video frames can
        # straddle a cell boundary and falsely imply 1200px/s movement. Keep
        # the original source until the measured span covers the .8s forecast.
        # Long gaps start a new measurement; repeated/older sources cannot
        # replace the newer baseline or add velocity.
        previous=self.previous
        gap=captured-previous[0] if previous is not None else None
        if gap is not None and gap<=0:
            return near_staging(point,stop,landmark)
        if gap is None or gap>1.5:
            self.previous=(captured,np.asarray(point).copy())
            return near_staging(point,stop,landmark)
        if gap<APPROACH_LOOKAHEAD:return near_staging(point,stop,landmark)
        self.previous=(captured,np.asarray(point).copy())
        return approaching_staging(point,previous,captured,stop,landmark)


def paw_white(rgb):
    return ((rgb.min(axis=2)>155)&(np.ptp(rgb,axis=2)<80)).astype(np.uint8)*255


@lru_cache(maxsize=1)
def pet_badge_templates():
    target=template('friendly-pet-paw')
    result=[]
    for scale in (.9,.95,1.,1.05,1.1):
        pixels=np.asarray(target.resize((round(target.width*scale),round(target.height*scale))))
        white=paw_white(pixels)
        # Only compare the paw and its immediate outline. The screenshot's
        # surrounding scenery and overlapping party bars are not icon pixels.
        mask=cv2.dilate(white,np.ones((5,5),np.uint8))
        result.append((pixels,white,mask))
    return tuple(result)


def friendly_pet_bar(rgb,x,y,width):
    """Match the attached paw, independent of pet name and scenery.

    Both the white paw shape and masked icon colors must match at the SAME
    location immediately left of this bar. Names can overlap party HP text.
    Neither white text alone nor an unrelated nearby badge excludes a bar.
    """
    h,w=rgb.shape[:2]
    left,top=max(0,x-44),max(0,y-29)
    badge=rgb[top:min(h,y+25),left:min(w,x+5)]
    if not badge.size:return False
    white=paw_white(badge)
    for pixels,shape,mask in pet_badge_templates():
        th,tw=shape.shape
        if th>badge.shape[0] or tw>badge.shape[1]:continue
        shapes=cv2.matchTemplate(white,shape,cv2.TM_CCORR_NORMED,mask=mask)
        shape_matches=np.isfinite(shapes)&(shapes>=.84)
        if not shape_matches.any():continue
        colors=cv2.matchTemplate(badge,pixels,cv2.TM_CCORR_NORMED,mask=mask)
        ys,xs=np.nonzero(shape_matches&np.isfinite(colors)&(colors>=.94))
        for by,bx in zip(ys,xs):
            # The template's right edge meets the bar start; its paw center
            # sits at bar height. Restrict association even when actors overlap.
            if abs(left+bx+tw-x)<=5 and abs(top+by+th*.55-y)<=5:return True
    return False


def enemy_bars(image,panel,details=None):
    """Count framed red HP bars, never red warning areas or character bodies.

    Recognized friendly pet bars are excluded. Unclear or unfamiliar badges
    still count, rather than treating an ambiguous bar as defeated enemies.
    """
    rgb=np.asarray(image.convert('RGB'));r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    # A brown floor strip between black HP text and a party bar can have
    # convincing top/bottom borders. Require the saturated red of HP fill,
    # rather than accepting reddish scenery solely because it has a frame.
    red=((r>105)&(r>g*2)&(r>b*2)&(g<125)).astype(np.uint8)*255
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


def mob_target_bar(image):
    """The selected ordinary mob has a compact HUD, even at very low HP.

    Require the monster crest, compact percentage and bar's right end.
    The battlefield's pet bars and red warning objects cannot supply this HUD.
    """
    rgb=np.asarray(image.convert('RGB'))
    if image.width!=780:return False
    top=round(image.height*.075)
    def gold(pixels):
        r,g,b=pixels.astype(np.int16).transpose(2,0,1)
        return ((r>110)&(g>80)&(r-g<100)&(g-b>45)).astype(np.uint8)*255
    search=rgb[top:round(image.height*.115),20:120]
    _,score,_,(_,y)=cv2.minMaxLoc(cv2.matchTemplate(gold(search),gold(np.asarray(template('boss-frame'))),cv2.TM_CCOEFF_NORMED))
    if score<.82:return False
    crest_y=top+y
    area=(rgb[crest_y+40:crest_y+75,175:225].min(axis=2)>125).astype(np.uint8)*255
    percent=template('mob-percent')
    matched=False
    for scale in (.95,1.,1.05):
        glyph=(np.asarray(percent.resize((round(percent.width*scale),round(percent.height*scale)))).min(axis=2)>125).astype(np.uint8)*255
        if cv2.minMaxLoc(cv2.matchTemplate(area,glyph,cv2.TM_CCOEFF_NORMED))[1]>=.73:
            matched=True;break
    if not matched:return False
    # Compact mob bars have grey bevels, unlike the black boss borders.
    # Match the end cap independently of the remaining red health fill.
    dark=(rgb[crest_y+45:crest_y+85,255:290].max(axis=2)<85).astype(np.uint8)*255
    end=(np.asarray(template('mob-bar-end')).max(axis=2)<85).astype(np.uint8)*255
    return cv2.minMaxLoc(cv2.matchTemplate(dark,end,cv2.TM_CCOEFF_NORMED))[1]>=.80


class MobClearance:
    def __init__(self,landmark,distance=720,settle=8,quiet=5):
        self.landmark=np.array(landmark);self.distance=distance
        self.settle,self.quiet=settle,quiet
        self.state='approach';self.previous=None;self.hold=None
        self.stopped_at=None;self.clear_since=None;self.last_input=-math.inf
        self.last_observed=None

    def travel_to(self,point):
        self.hold=np.array(point);self.state='travel'

    def update(self,point,now,enemies,boss=False):
        if self.last_observed is None or now-self.last_observed>2:
            self.clear_since=None
        self.last_observed=now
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
            # Let Auto finish enemies already at the stop. Correcting position
            # during their fight repeatedly interrupts combat and sends the
            # character back and forth. Arrival gathering is handled once.
            if enemies:
                self.clear_since=None
                return 'settle' if self.gathering(now) else 'fight'
            if np.linalg.norm(point-self.hold)>180:
                self.clear_since=None;return 'return'
            if self.clear_since is None:self.clear_since=now
            if now-self.stopped_at>=self.settle and self.clear_since is not None and now-self.clear_since>=self.quiet:
                self.state='cleared'
        return self.state

    def input_stopped(self,now):
        self.state='settle';self.stopped_at=now;self.clear_since=None;self.last_input=now

    def gathering(self,now):
        return self.state=='settle' and self.stopped_at is not None and now-self.stopped_at<2


class TravelProgress:
    """Sending joystick input is not evidence of approaching the stop."""
    def __init__(self,timeout=15):
        self.timeout=timeout;self.best=None;self.at=None

    def stalled(self,point,goal,now):
        distance=float(np.linalg.norm(np.asarray(point)-goal))
        if self.best is None or distance<self.best-60:
            self.best=distance;self.at=now
        return now-self.at>=self.timeout

    def reset(self):self.best=None;self.at=None
