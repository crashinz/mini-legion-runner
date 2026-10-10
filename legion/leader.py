"""Read the visible minimap coordinates; never read game memory."""
from functools import lru_cache
import re
import cv2
import numpy as np
from .config import assets


def coordinate_parts(image):
    if image.width!=780 or not 1350<=image.height<=1420:return []
    # This is the coordinate label inside the dungeon minimap, not its name.
    rgb=np.asarray(image.crop((580,280,725,313)))
    white=((rgb.min(axis=2)>170)&(rgb.max(axis=2)-rgb.min(axis=2)<60)).astype(np.uint8)*255
    _,labels,stats,_=cv2.connectedComponentsWithStats(white)
    bodies=[(i,*s) for i,s in enumerate(stats[1:],1) if 8<=s[3]<=17 and 2<=s[2]<=14 and s[4]>=10]
    if not 5<=len(bodies)<=9:return []
    baseline=round(np.median([y+h for _,x,y,w,h,a in bodies]))
    bodies=[s for s in bodies if abs(s[2]+s[4]-baseline)<=2]
    if not 5<=len(bodies)<=9:return []
    left=min(s[1] for s in bodies);right=max(s[1]+s[3] for s in bodies)
    # Compression can leave just two white pixels in the comma. Require its
    # baseline and position BETWEEN numeric groups, rather than accepting a
    # brighter speck beside a parenthesis as the separator.
    commas=[(i,*s) for i,s in enumerate(stats[1:],1) if 1<=s[2]<=4 and 2<=s[3]<=5 and
            left<s[0]<right and abs(s[1]+s[3]-baseline)<=2 and s[4]>=2 and
            2<=sum(x+w<=s[0] for _,x,y,w,h,a in bodies)<=4 and
            2<=sum(x>=s[0]+s[2] for _,x,y,w,h,a in bodies)<=4]
    if len(commas)!=1:return []
    ordered=sorted(bodies+commas,key=lambda s:s[1])
    # A missing digit leaves a wide gap. Do not silently read (105,28) as
    # (15,28) when the zero is covered or removed.
    if any(b[1]-(a[1]+a[3])>6 for a,b in zip(ordered,ordered[1:])):return []
    result=[]
    for i,x,y,w,h,_ in ordered:
        part=(labels[y:y+h,x:x+w]==i).astype(np.uint8)*255
        result.append((part,w/h))
    return result


@lru_cache(maxsize=1)
def coordinate_templates():
    with np.load(assets()/'navigation'/'coordinate-digits.npz',allow_pickle=False) as data:
        return data['labels'],data['ratios'],data['masks']


def read_coordinates(image):
    parts=coordinate_parts(image)
    if not parts:return None
    # Minimap digits often stay identical through a fight. Cache only the
    # segmented pixel content, never the screen position or a previous reading:
    # any changed/obscured glyph still gets the full confidence checks below.
    return decode_coordinate_parts(tuple((part.shape,part.tobytes()) for part,_ in parts))


@lru_cache(maxsize=128)
def decode_coordinate_parts(key):
    parts=[(np.frombuffer(pixels,np.uint8).reshape(shape),shape[1]/shape[0]) for shape,pixels in key]
    labels,ratios,masks=coordinate_templates();text=''
    for index,(part,ratio) in enumerate(parts):
        # Segmentation already requires exactly one small baseline comma.
        # Its two-to-five pixels of height change aspect ratio dramatically
        # with scaling; applying the digit template ratio gate rejects valid
        # labels such as (18,52) at the live LDPlayer resolution.
        if part.shape[0]<=5 and part.shape[1]<=4:
            text+=',';continue
        sample=cv2.resize(part,(12,16),interpolation=cv2.INTER_AREA).astype(np.float32)/255
        scores=2*np.minimum(masks,sample).sum(axis=(1,2))/(masks.sum(axis=(1,2))+sample.sum())
        scores[np.abs(ratios-ratio)>.25]=0
        ranked=sorted((float(scores[labels==c].max()),str(c)) for c in set(labels))
        # A one-pixel antialiasing change widens the thin parentheses by 25%.
        # Permit that only at the two label boundaries with a stronger margin
        # over every other glyph. Numeric confidence thresholds stay unchanged.
        boundary=(index==0 and ranked[-1][1]=='(' or index==len(parts)-1 and ranked[-1][1]==')')
        minimum,margin=(.70,.10) if boundary else (.82,.025)
        if ranked[-1][0]<minimum or ranked[-1][0]-ranked[-2][0]<margin:return None
        text+=ranked[-1][1]
    if not re.fullmatch(r'\((?:0|[1-9]\d{0,2}),(?:0|[1-9]\d{0,2})\)',text):return None
    return tuple(map(int,text[1:-1].split(',')))


class LeaderPosition:
    def __init__(self,max_gap=.5):self.previous=None;self.confirmed=None;self.max_gap=max_gap

    def locate(self,image,view,captured):
        # A pending scanner result can arrive after a newer raw/registered
        # frame. It cannot replace the coordinate history or count as a second
        # reading; keep the newer evidence for the next real observation.
        if self.previous is not None and captured<=self.previous[1]:return None
        value=read_coordinates(image)
        old=self.previous;self.previous=(value,captured)
        if value is None or old is None or not .025<=captured-old[1]<=self.max_gap:return None
        # After initial agreement, accept plausible cell-to-cell travel so the
        # anchor does not jump back to screen centre during a joystick drag.
        if old[0]!=value:
            if self.confirmed is None:return None
            previous,at=self.confirmed
            if not 0<captured-at<=self.max_gap or np.linalg.norm(np.subtract(value,previous))*60>480*(captured-at)+85:
                self.confirmed=None;return None
        # UI shows integer logic cells. Use their centres and retain at least
        # 45 pixels of clearance elsewhere to cover cell quantization.
        point=cv2.invertAffineTransform(view.screen_to_map)@np.array([value[0]*60+30,value[1]*60+30,1.])
        x,y=np.rint(point).astype(int);w,h=image.size
        if not (0<=x<w and h*.27<=y<h*.78) or not view.walkable[y,x]:return None
        self.confirmed=(value,captured)
        return int(x),int(y)
