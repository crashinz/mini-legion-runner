"""Visible fishing gauge tracking, short-horizon prediction, and catch loop."""
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
import time

import cv2
import numpy as np
from PIL import Image

from .config import assets
from .vision import normalized
from .adb import DeviceError
from .capture import FastCapture,InputNotReady


@lru_cache(maxsize=16)
def template(name):
    folder='quests' if name in ('gratz','confirm') else 'fishing'
    return np.asarray(Image.open(assets()/folder/f'{name}.png').convert('RGB'))


@lru_cache(maxsize=16)
def gray_template(name):return cv2.cvtColor(template(name),cv2.COLOR_RGB2GRAY)


def find(rgb,name,box,threshold=.82):
    h,w=rgb.shape[:2];x0,y0,x1,y1=[round(v*(w if i%2==0 else h)) for i,v in enumerate(box)]
    crop=rgb[y0:y1,x0:x1];target=template(name)
    if any(a<b for a,b in zip(crop.shape[:2],target.shape[:2])):return None
    _,score,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY),gray_template(name),cv2.TM_CCOEFF_NORMED))
    th,tw=target.shape[:2]
    if score<threshold or crop[y:y+th,x:x+tw].mean()<target.mean()*.84:return None
    return x0+x+tw/2,y0+y+th/2


@dataclass
class Gauge:
    fish: float
    green: float
    height: float
    top: float
    bottom: float
    pull: tuple


@dataclass
class Screen:
    gauge: Gauge=None
    start: tuple=None
    free: bool=False
    raid_off: bool=False
    reward: tuple=None
    failure: tuple=None


class Vision:
    def __init__(self):
        self.green_height=None;self.gauge_bounds=None;self.image_size=None

    def bounds(self,rgb,x,y):
        if self.gauge_bounds is not None:return self.gauge_bounds
        h=rgb.shape[0]
        # Learn the horizontal black borders while the fish cannot cover them.
        # Dark lava scenery can extend past either end: thresholding every dark
        # row incorrectly enlarged S Pond's gauge until it failed the size check.
        upper=(round(h*.395),round(h*.42))
        lower=(round(h*.575),round(h*.60))
        if not upper[1]+26<y<lower[0]-26:return None
        levels=rgb[:,x-8:x+9].max(axis=2).mean(axis=1)
        edges=[]
        for low,high in (upper,lower):
            edge=low+int(np.argmin(levels[low:high]))
            if levels[edge]>65 or max(levels[edge-4],levels[edge+4])-levels[edge]<8:return None
            edges.append(edge)
        top,bottom=float(edges[0]+3),float(edges[1]-3)
        if not 230<bottom-top<275:return None
        self.gauge_bounds=(top,bottom)
        return self.gauge_bounds

    def observe(self,image):
        rgb=np.asarray(image);h,w=rgb.shape[:2]
        if w!=780 or not 1350<=h<=1420:return Screen()
        if self.image_size!=(w,h):
            self.green_height=None;self.gauge_bounds=None;self.image_size=(w,h)
        # The bright Pull control proves the active game is uncovered. Check it
        # first; scanning large reward/menu regions on every moving frame added
        # avoidable processing delay to the live feed.
        pull=find(rgb,'pull',(.70,.68,.92,.80),.80)
        if pull is None:
            if find(rgb,'nothing-caught',(.20,.38,.80,.55),.90):
                return Screen(failure=find(rgb,'failure-confirm',(.25,.48,.75,.65),.90))
            gratz=find(rgb,'gratz',(.18,.15,.83,.48))
            if gratz:
                confirm=find(rgb,'confirm',(.25,.48,.75,.75))
                return Screen(reward=confirm)
            start=find(rgb,'start',(.35,.65,.65,.75))
            if start and find(rgb,'drop',(.3,.49,.7,.57)):
                self.green_height=None;self.gauge_bounds=None
                return Screen(start=start,free=find(rgb,'free',(.4,.63,.59,.68)) is not None,
                              raid_off=find(rgb,'raid-off',(.40,.70,.51,.76),.93) is not None)
            return Screen()
        fish=find(rgb,'fish',(.54,.39,.65,.605),.73)
        if fish is None:return Screen()
        x,y=map(round,fish)
        bounds=self.bounds(rgb,x,y)
        if bounds is None:return Screen()
        top,bottom=bounds
        column=rgb[round(top):round(bottom)+1,x-6:x+7].astype(np.int16)
        r,g,b=column.transpose(2,0,1)
        mask=((g>205)&(g-r>60)&(g-b>70)).sum(axis=1)>=7
        rows=np.flatnonzero(mask)+round(top)
        if len(rows)<4:return Screen()
        low,high=float(rows.min()),float(rows.max())
        # The opaque fish icon covers the green. Learn its full height on clear
        # frames, then recover an obscured edge from the other visible edge.
        obscured_low=abs(low-y)<26
        obscured_high=abs(high-y)<26
        span=high-low+1
        if not obscured_low and not obscured_high and 40<=span<=115:
            self.green_height=span
        if self.green_height is None:return Screen()
        height=self.green_height
        if not obscured_low and not obscured_high:
            if abs(span-height)>5:return Screen()
            green=(low+high)/2
        elif obscured_low and not obscured_high:green=high-(height-1)/2
        elif obscured_high and not obscured_low:green=low+(height-1)/2
        else:return Screen()
        if not top+height/2-4<=green<=bottom-height/2+4:return Screen()
        return Screen(gauge=Gauge(float(y),green,height,top,bottom,pull))



def reflected(position,low,high):
    width=high-low
    return low+width-np.abs((position-low)%(2*width)-width)


def arrival_window(horizon,uncertainty):
    # Aim at the middle of the calibration interval; its two ends must still
    # leave the fish inside the green. Keep more clearance at the midpoint.
    early=max(0,horizon-max(.025,uncertainty));late=horizon+.025
    return ((early,.36),((early+late)/2,.24),(late,.36)) if uncertainty else ((early,.28),(horizon,.28),(late,.28))


class BounceAim:
    """Learn the visible back-and-forth motion when a straight fit stalls.

    The client reverses direction before stepping past either end. Its effective
    turning points depend on frame timing, so fit them from observed positions
    instead of assuming that the icon touches the black gauge border.
    """
    def __init__(self):self.samples=deque(maxlen=85);self.decision_at=None

    def observe(self,gauge,stamp):
        if self.samples and (stamp<=self.samples[-1][0] or stamp-self.samples[-1][0]>.18):
            self.samples.clear()
        self.samples.append((stamp,gauge))
        while self.samples and stamp-self.samples[0][0]>2.8:self.samples.popleft()

    @staticmethod
    def fit(times,values,top,bottom,radius):
        differences=np.diff(values);intervals=np.diff(times)
        good=(np.abs(differences)>3)&(intervals>.015)&(intervals<.08)
        if np.count_nonzero(good)<8:return None
        directions=np.sign(differences[np.abs(differences)>2])
        if np.count_nonzero(np.diff(directions))<2:return None
        speed=np.median(np.abs(differences[good]/intervals[good]))
        direction=directions[-1]
        if not 50<speed<1000 or not direction:return None
        centers=np.arange((top+bottom)/2-6,(top+bottom)/2+7,3)
        radii=np.arange((bottom-top)/2-radius-15,(bottom-top)/2-radius+1,3)
        speeds=np.linspace(speed*.75,speed*1.25,15)*direction
        center,extent,velocity,offset=np.meshgrid(centers,radii,speeds,np.arange(-8,9,4),indexing='ij')
        center,extent,velocity,offset=[x.ravel() for x in (center,extent,velocity,offset)]
        low,high=center-extent,center+extent
        predicted=reflected(values[-1]+offset[:,None]+velocity[:,None]*times,low[:,None],high[:,None])
        error=np.sqrt(np.mean((predicted-values)**2,axis=1))
        best=int(np.argmin(error))
        return error[best],low[best],high[best],velocity[best],values[-1]+offset[best]

    def ready(self,gauge,stamp,now,lead,clock=None,timing_uncertainty=0):
        if not 0<=now-stamp<=.25 or len(self.samples)<20:return False
        times=np.array([s[0] for s in self.samples]);times-=times[-1]
        if not 1.5<=-times[0]<=3:return False
        fish=self.fit(times,np.array([s[1].fish for s in self.samples]),gauge.top,gauge.bottom,20)
        green=self.fit(times,np.array([s[1].green for s in self.samples]),gauge.top,gauge.bottom,gauge.height/2)
        if fish is None or green is None or fish[0]>8 or green[0]>5:return False
        uncertainty=np.hypot(fish[0],green[0])
        # A periodic fit must not fold a currently out-of-range position back
        # into its learned range and invent a reversal before it is observed.
        for model,position in ((fish,gauge.fish),(green,gauge.green)):
            if not model[1]<position<model[2]:return False
        # Include fitting time in the live prediction, not just video delay.
        if clock is not None:now=clock()
        if not 0<=now-stamp<=.25:return False
        self.decision_at=now
        horizon=now-stamp+lead
        # The client reverses BEFORE an end-crossing step. Its turning point
        # varies with the game frame interval, unlike continuous reflection.
        # Never pull near either learned turning point, even if the model says
        # both objects overlap there. Leave a game-step margin at both ends.
        for delay,tolerance in arrival_window(horizon,timing_uncertainty):
            # Only project the observed direction. Wait for new samples after
            # a turn instead of using a guessed future reflected position.
            f=gauge.fish+fish[3]*delay
            g=gauge.green+green[3]*delay
            if not fish[1]+max(20,abs(fish[3])*.05)<f<fish[2]-max(20,abs(fish[3])*.05):return False
            if not green[1]+max(15,abs(green[3])*.05)<g<green[2]-max(15,abs(green[3])*.05):return False
            if abs(f-g)+uncertainty>gauge.height*tolerance:return False
        return True


class Aim:
    def __init__(self):
        self.samples=deque(maxlen=8);self.reason="Learning movement";self.bounce=BounceAim();self.decision_at=None

    def ready(self,gauge,stamp,now,lead=.025,clock=None,timing_uncertainty=0):
        self.bounce.observe(gauge,stamp)
        self.decision_at=None
        if self.straight_ready(gauge,stamp,now,lead,clock,timing_uncertainty):return True
        if now-stamp>.08 and self.bounce.ready(gauge,stamp,now,lead,clock,timing_uncertainty):
            self.decision_at=self.bounce.decision_at
            self.reason='Central overlap predicted away from gauge turns';return True
        return False

    def straight_ready(self,gauge,stamp,now,lead,clock=None,timing_uncertainty=0):
        if self.samples and (stamp<=self.samples[-1][0] or stamp-self.samples[-1][0]>.18):
            self.samples.clear()
        self.samples.append((stamp,gauge))
        self.reason='Learning movement'
        count=3 if now-stamp<=.08 else 5
        if len(self.samples)<count:return False
        if not 0<=now-stamp<=.25:
            self.reason='Frame too old to predict safely';return False
        samples=list(self.samples)[-count:];times=np.array([s[0] for s in samples]);times-=times[-1]
        if not (.04 if count==3 else .09)<=-times[0]<=.30:return False
        velocities=[];errors=[]
        for field in ('fish','green'):
            values=np.array([getattr(s[1],field) for s in samples])
            slope,offset=np.polyfit(times,values,1)
            residual=np.max(np.abs(values-(times*slope+offset)))
            if residual>3 or not 35<abs(slope)<950:
                self.reason='Waiting for steady movement';return False
            differences=np.diff(values)
            if differences.min()<-2 and differences.max()>2:
                self.reason='Waiting after direction change';return False
            velocities.append(slope);errors.append(residual)
        if clock is not None:now=clock()
        if not 0<=now-stamp<=.25:return False
        horizon=now-stamp+lead
        # Five agreeing positions are required before a longer prediction.
        # Residual error grows with the distance extrapolated beyond the fit.
        error=0 if count==3 else (sum(errors)+1)*(1+horizon/(-times[0]))
        for delay,tolerance in arrival_window(horizon,timing_uncertainty):
            fish=gauge.fish+velocities[0]*delay
            green=gauge.green+velocities[1]*delay
            if not gauge.top+34<fish<gauge.bottom-34:
                self.reason='Waiting away from gauge ends';return False
            if not gauge.top+gauge.height/2+8<green<gauge.bottom-gauge.height/2-8:
                self.reason='Waiting away from gauge ends';return False
            limit=tolerance if timing_uncertainty else (.24 if count==3 else .30)
            if abs(fish-green)+error>gauge.height*limit:
                self.reason='Waiting for central overlap';return False
        self.reason='Central overlap predicted'
        self.decision_at=now
        return True


class Policy:
    def __init__(self,limit=1,bait=False):
        self.limit=limit;self.bait=bait;self.pulls=0;self.catches=0
        self.failures=0
        self.phase='ready';self.sent_at=-100.;self.done=False;self.reward_at=None
        self.status='Open a fishing pond, with Raid unchecked.'

    def next(self,screen,now,aligned=False,finish=False):
        if self.done or now-self.sent_at<.3:return None
        if screen.failure:
            if self.phase=='ready':
                self.phase='failure';self.reward_at=now
                self.status='Previous failed result visible; closing it without adding a catch or attempt.'
            if self.phase=='pulled':
                self.failures+=1;self.phase='failure';self.reward_at=now
                self.status='Nothing caught; this attempt failed. Showing result for 5 seconds.'
            if self.phase=='failure' and now-self.reward_at<5:return None
            if self.phase=='failure' or self.phase=='closing' and now-self.sent_at>1:
                self.status='Closing the failed attempt.'
                return 'confirm',screen.failure
            return None
        if screen.reward:
            if self.phase=='pulled':
                self.catches+=1;self.phase='reward';self.reward_at=now
                self.status='Fish caught; showing reward for 5 seconds.'
            if self.phase=='reward' and now-self.reward_at<5:return None
            if self.phase=='reward' or self.phase=='closing' and now-self.sent_at>1:
                self.status='Confirming catch reward.'
                return 'confirm',screen.reward
            return None
        if self.phase=='closing':
            if screen.start:
                self.phase='ready'
                if finish or self.limit and self.pulls>=self.limit:
                    self.done=True;self.status=f'Finished: {self.catches} catches, {self.failures} failed attempts.';return None
            else:return None
        if self.phase=='pulled':
            self.status='Pull sent; waiting for a confirmed catch. Unrecognized results need attention.'
            return None
        if screen.start:
            if self.phase=='starting':
                self.status='Start sent; waiting for the fishing gauge.'
                return None
            if finish or self.limit and self.pulls>=self.limit:self.done=True;return None
            if not screen.raid_off:self.status='Uncheck Raid in the fishing Start window.';return None
            if not screen.free and not self.bait:
                self.done=True;self.status='Free attempts finished (or Free label unreadable).';return None
            self.status='Starting the next fish.'
            return 'start',screen.start
        if screen.gauge and self.phase in ('ready','starting','active'):
            self.phase='active';self.status='Tracking fish and green zone; waiting for the middle.'
            if aligned:return 'pull',screen.gauge.pull
        return None

    def sent(self,kind,now):
        self.sent_at=now
        if kind=='pull':self.pulls+=1;self.phase='pulled'
        elif kind=='start':self.phase='starting'
        elif kind=='confirm':self.phase='closing'


class FishingRunner:
    def __init__(self,adb,cfg,control,emit=lambda *args:None):
        self.adb=adb;self.cfg=cfg;self.control=control;self.emit=emit;self.last_image=None
        self.policy=Policy(cfg.get('fishing_runs',1),cfg.get('fishing_bait',False))

    def run(self):
        cv2.setNumThreads(2)
        native=self.adb.screenshot();self.last_image=normalized(native)
        feed=FastCapture(self.adb,native.size,touch=True)
        vision=Vision();aim=Aim();stamp=0.;pending=None;reported=0;status=None;preview_at=0.;missing_at=time.monotonic();diagnostic_at=0.;seen=0;recognized=0
        self.emit('log','Fishing: direct video and fast Pull input. F8 pauses; F9 stops.')
        connection_status=None;generation=feed.reconnections
        try:
            while not self.policy.done:
                was_paused=self.control.paused.is_set();self.control.check()
                if was_paused:aim=Aim();pending=None;stamp=time.monotonic()
                if self.policy.phase=='ready':self.control.check_boundary()
                frame=feed.latest(after=stamp,max_age=.35)
                if frame is None:
                    if feed.error:raise DeviceError(str(feed.error))
                    message=feed.status or 'Connecting fishing video and fast input...'
                    if message!=connection_status and (feed.status is None or 'direct framed' not in message):
                        connection_status=message;status=None
                        self.emit('stage',message);self.emit('log',message)
                    if time.monotonic()-missing_at>30:
                        raise DeviceError('Fishing needs fresh direct video and fast input. '+str(feed.status or 'No fresh frames received.'))
                    self.control.wait(.01);continue
                if generation!=feed.reconnections:
                    generation=feed.reconnections;aim=Aim();pending=None;vision=Vision()
                    self.emit('log','Fishing connection restored; checking the current screen before any input.')
                connection_status=None
                native,stamp=frame;missing_at=time.monotonic()
                image=normalized(native);self.last_image=image;obs=vision.observe(image)
                seen+=1;recognized+=int(obs.gauge is not None)
                # Source timestamps deliberately include the complete ADB clock
                # calibration allowance for freshness. Aiming must cover that
                # interval rather than assuming every millisecond is real lag.
                calibration=getattr(getattr(feed,'clock',None),'uncertainty',None)
                timing_uncertainty=calibration if isinstance(calibration,(int,float)) else 0
                aligned=obs.gauge is not None and aim.ready(obs.gauge,stamp,time.monotonic(),self.cfg.get('fishing_lead_ms',25)/1000,clock=time.monotonic,timing_uncertainty=timing_uncertainty)
                if obs.gauge is None:aim=Aim()
                if time.monotonic()-diagnostic_at>=5:
                    age=round((time.monotonic()-stamp)*1000)
                    self.emit('log',f'Fishing checks: {recognized}/{seen} gauges; frame age {age} ms; {aim.reason if obs.gauge else "waiting for gauge or menu"}. Capture: {feed.status}')
                    diagnostic_at=time.monotonic();seen=0;recognized=0
                action=self.policy.next(obs,self.control.active_time(),aligned,self.control.finish_requested)
                if self.policy.catches!=reported:
                    reported=self.policy.catches;self.emit('fishing_count',reported)
                    self.emit('log',f'Fish caught: {reported} confirmed; Pull attempts: {self.policy.pulls}.')
                if status!=self.policy.status:
                    status=self.policy.status;self.emit('stage',status);self.emit('log',status)
                if self.control.preview.is_set() and time.monotonic()-preview_at>.3:
                    self.emit('image',image);preview_at=time.monotonic()
                if action and (action[0]=='pull' or pending==action):
                    # Never let a pause turn a previously safe target into a late click.
                    if self.control.paused.is_set():pending=None;continue
                    self.control.check()
                    if action[0]=='start':self.control.check_boundary()
                    if time.monotonic()-stamp>.25:pending=None;continue
                    if action[0]=='pull' and time.monotonic()-aim.decision_at>.015:
                        pending=None;continue
                    x,y=action[1]
                    try:feed.tap(x*native.width/780,y*native.height/image.height)
                    except InputNotReady:
                        aim=Aim();pending=None
                        continue
                    self.policy.sent(action[0],self.control.active_time());pending=None
                    self.emit('log',f'Fishing action: {action[0]}; frame age {round((time.monotonic()-stamp)*1000)} ms.')
                    if action[0]=='pull':
                        g=obs.gauge
                        trace='; '.join(f'{(t-stamp)*1000:.0f}ms {s.fish:.1f}/{s.green:.1f}' for t,s in aim.samples)
                        self.emit('log',f'Fishing aim: {aim.reason}; fish/green {g.fish:.1f}/{g.green:.1f}, green height {g.height:.1f}, input lead {self.cfg.get("fishing_lead_ms",25)} ms, clock uncertainty {timing_uncertainty*1000:.0f} ms. Recent fish/green: {trace}.')
                    if action[0]!='pull':aim=Aim()
                else:pending=action
                self.control.wait(.005)
        finally:feed.close()
        self.emit('log',f'Fishing finished: {self.policy.catches} confirmed catches, {self.policy.pulls} Pull attempts. {self.policy.status}')
