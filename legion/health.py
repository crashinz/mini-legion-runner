"""Read only the leader's bottom-left percentage; never infer party safety."""
from collections import deque
from functools import lru_cache
import cv2
import numpy as np
from .config import assets


@lru_cache(maxsize=1)
def glyphs():
    with np.load(assets()/'health'/'digits.npz',allow_pickle=False) as data:
        return data['labels'],data['ratios'],data['masks']


def read_health(image):
    """Return a percentage or None for an obscured/ambiguous normalized HUD."""
    if image.size!=(780,1387):return None
    rgb=np.asarray(image.crop((40,1158,108,1180)),dtype=np.int16)
    r,g,b=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
    mask=((r>140)&(g>120)&(g-b>45)&(r-g<110)).astype(np.uint8)*255
    _,components,stats,_=cv2.connectedComponentsWithStats(mask)
    for i,(_,_,_,h,area) in enumerate(stats[1:],1):
        if area<9 or h<3:mask[components==i]=0
    cols=np.flatnonzero(mask.any(axis=0))
    groups=np.split(cols,np.where(np.diff(cols)>1)[0]+1)
    if not 2<=len(groups)<=4 or not len(cols):return None
    labels,ratios,templates=glyphs()
    text=''
    for i,columns in enumerate(groups):
        part=mask[:,columns[0]:columns[-1]+1]
        ys=np.flatnonzero(part.any(axis=1));part=part[ys[0]:ys[-1]+1]
        h,w=part.shape
        if not 10<=h<=18 or not 4<=w<=18:return None
        sample=cv2.resize(part,(12,16),interpolation=cv2.INTER_AREA).astype(np.float32)/255
        scores=2*np.minimum(templates,sample).sum(axis=(1,2))/(templates.sum(axis=(1,2))+sample.sum())
        scores[np.abs(ratios-w/h)>.3]=0
        allowed='%' if i==len(groups)-1 else '0123456789'
        candidates=sorted(((float(scores[labels==c].max()),c) for c in allowed),reverse=True)
        score,char=candidates[0]
        if score<.79 or (len(candidates)>1 and score-candidates[1][0]<.025):return None
        text+=char
    value=int(text[:-1])
    return value if value<=100 and str(value)==text[:-1] else None


class CharacterHealth:
    """Two-frame readings and bounded warning windows, independent of movement."""
    def __init__(self):
        self.samples=deque()
        self.pending=None
        self.stable=None
        self.stable_at=None
        self.window=None
        self.events=[]
        self.last_time=None

    def observe(self,value,now,warning=False):
        self.last_time=now
        while self.samples and now-self.samples[0][0]>2:self.samples.popleft()
        if self.window and (now-self.window['last_warning']>3.5 or now-self.window['start']>8):
            self.finish()
        if warning:
            if self.window is None:
                baseline=self.samples[0][1] if self.samples else None
                self.window=dict(start=now,last_warning=now,before=baseline,minimum=None,after=None,readings=0)
            self.window['last_warning']=now
        if value is None:
            self.pending=None
            return
        previous=self.pending
        self.pending=(value,now)
        if previous is None or previous[0]!=value or not .025<=now-previous[1]<=.5:return
        if self.stable is not None and self.stable_at is not None and now-self.stable_at<=1:
            drop=self.stable-value
            if drop>=3:
                context='near a detected warning' if self.window else 'without a matched warning'
                self.events.append(f'Character health drop: {self.stable}% -> {value}% ({drop} percentage points), {context}. Damage source and other party members unverified.')
        self.stable=value;self.stable_at=now
        self.samples.append((now,value))
        if self.window:
            w=self.window
            w['minimum']=value if w['minimum'] is None else min(w['minimum'],value)
            w['after']=value;w['readings']+=1

    def finish(self):
        if self.window is None:return
        w=self.window;self.window=None
        if w['before'] is None or w['minimum'] is None:
            self.events.append('Character health near warning: insufficient readable before/after samples; outcome unknown.')
            return
        drop=max(0,w['before']-w['minimum'])
        result=f'drop of {drop} percentage points observed' if drop else 'no drop observed; healing or missed samples can conceal damage'
        self.events.append(f'Character health near warning: before {w["before"]}%, minimum {w["minimum"]}%, last {w["after"]}%; {result}. Other party members unverified.')

    def drain(self):
        result=self.events;self.events=[]
        return result
