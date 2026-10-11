"""Repeatable quest recognition and a reward-confirmed, screen-driven loop."""
from dataclasses import dataclass
from functools import lru_cache
import time

import cv2
import numpy as np
from PIL import Image

from .config import assets
from .adb import DeviceError
from .vision import normalized, matches
from .rewards import read_rewards,RewardReadings


@lru_cache(maxsize=12)
def template(name):
    return Image.open(assets()/'quests'/f'{name}.png').convert('RGB')


def blue(pixels):
    r,g,b=np.asarray(pixels,dtype=np.int16).transpose(2,0,1)
    return ((b-r>35)&(g-r>10)&(b-g>10)&(g>60)&(b>125)).astype(np.uint8)*255


def trimmed(mask):
    yy,xx=np.where(mask)
    if not len(xx):return None
    return mask[yy.min():yy.max()+1,xx.min():xx.max()+1]


def text_shape(mask,height=20):
    mask=trimmed(mask)
    if mask is None:return None
    return cv2.resize(mask,(max(1,round(mask.shape[1]*height/mask.shape[0])),height),interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=1)
def suffixes():
    targets=[]
    for name in ('repeat','repeat-video','repeat-details'):
        shape=text_shape(blue(template(name)))
        for scale in (.85,1,1.15,1.25):
            target=cv2.resize(shape,(round(shape.shape[1]*scale),20),interpolation=cv2.INTER_AREA)
            targets.append(cv2.GaussianBlur(target.astype(np.float32),(3,3),.6))
    return targets


def repeat_suffix(mask):
    shape=text_shape(mask)
    if shape is None:return None
    source=cv2.GaussianBlur(shape.astype(np.float32),(3,3),.6)
    source=np.pad(source,((2,2),(2,2)))
    best=None
    for target in suffixes():
        if source.shape[1]<target.shape[1]:continue
        scores=cv2.matchTemplate(source,target,cv2.TM_CCOEFF_NORMED)
        _,score,_,(x,y)=cv2.minMaxLoc(scores)
        # The literal suffix must finish the line, not match a blue object in it.
        if score>=.70 and abs(x+target.shape[1]-(source.shape[1]-2))<=8:
            if best is None or score>best[0]:best=(score,max(0,x-2)*mask.shape[0]/20)
    return best


@lru_cache(maxsize=1)
def named_repeats():
    # CF1007001 is repeatable (reTaksTimes=-1), but its client title omits
    # '(Repeat)'. These recorded name variants do not admit other blue quests.
    return [trimmed(blue(template(name))) for name in
            ('wolf-sorrow','wolf-sorrow-link','wolf-sorrow-link-complete','wolf-sorrow-tracker')]


def named_repeat(mask):
    mask=trimmed(mask) if mask is not None else None
    if mask is None:return False
    for target in named_repeats():
        ratio=(mask.shape[1]/mask.shape[0])/(target.shape[1]/target.shape[0])
        if not .92<ratio<1.08:continue
        shapes=[cv2.GaussianBlur(cv2.resize(value,(160,24),interpolation=cv2.INTER_AREA)
                                .astype(np.float32),(3,3),.6) for value in (mask,target)]
        if cv2.matchTemplate(*shapes,cv2.TM_CCOEFF_NORMED)[0,0]>=.90:return True
    return False


def wolf_complete(objective):
    # Unlike its green *in-progress count*, this exact white completeDesc is
    # emitted only for TASK_STATE_COMPLETE. Do not use green pixels for Wolf.
    def white(rgb):
        rgb=np.asarray(rgb,dtype=np.int16)
        return ((rgb.min(axis=2)>190)&(rgb.max(axis=2)-rgb.min(axis=2)<55)).astype(np.uint8)*255
    source=white(objective)
    target=trimmed(white(template('wolf-sorrow-complete')))
    for scale in (.9,.95,1,1.05,1.1):
        sample=cv2.resize(target,(round(target.shape[1]*scale),round(target.shape[0]*scale)))
        if source.shape[0]<sample.shape[0] or source.shape[1]<sample.shape[1]:continue
        if cv2.minMaxLoc(cv2.matchTemplate(source,sample,cv2.TM_CCOEFF_NORMED))[1]>=.88:return True
    return False


@dataclass
class Label:
    box: tuple
    mask: np.ndarray
    ready: bool=False
    progress: np.ndarray=None
    link: bool=False

    @property
    def point(self):
        x,y,w,h=self.box
        return (x+w/2,y+h/2)


def title_name(mask):
    suffix=repeat_suffix(mask)
    if suffix is None:return trimmed(mask) if named_repeat(mask) else None
    boundary=round(suffix[1])
    # Template scaling can place the suffix boundary one pixel into its opening
    # parenthesis. Split at the adjacent word space, never include that fragment
    # in the name's bounding box (it would stretch every glyph during resizing).
    empty=~mask.any(axis=0)
    edges=np.diff(np.r_[False,empty,False].astype(np.int8))
    gaps=zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))
    nearby=[(start,end) for start,end in gaps
            if end-start>=max(3,mask.shape[0]*.18)
            and abs(end-boundary)<=mask.shape[0]*.6 and start>0]
    if nearby:boundary=min(nearby,key=lambda gap:abs(gap[1]-boundary))[0]
    return trimmed(mask[:,:max(1,boundary)])


def same_title(a,b):
    """Match the name, not just the suffix shared by unrelated repeat quests."""
    a=title_name(a);b=title_name(b)
    if a is None or b is None:return False
    if not .78<(a.shape[1]/a.shape[0])/(b.shape[1]/b.shape[0])<1.28:return False
    a=cv2.resize(a,(160,24),interpolation=cv2.INTER_AREA)>50
    b=cv2.resize(b,(160,24),interpolation=cv2.INTER_AREA)>50
    da=cv2.dilate(a.astype(np.uint8),np.ones((3,3),np.uint8))
    db=cv2.dilate(b.astype(np.uint8),np.ones((3,3),np.uint8))
    score=.5*((a*db).sum()/max(1,a.sum())+(b*da).sum()/max(1,b.sum()))
    return score>=.85


def wrapped_title(mask,stats,index):
    """Unwrap adjacent tracker lines, but require the literal Repeat suffix."""
    x,y,w,h,_=map(int,stats[index]);part=trimmed(mask[y:y+h,x:x+w])
    if part is None:return None
    if repeat_suffix(part) or named_repeat(part):return part,(x,y,w,h),set()
    variants=[part];used=set();last_y=y;last_h=h
    right=x+w;bottom=y+h
    for _ in range(2):
        following=[(i,row) for i,row in enumerate(stats) if i!=index and i not in used
                   and 0<=int(row[1])-(last_y+last_h)<=max(10,round(h*.6))
                   and abs(int(row[0])-x)<=12 and 7<=row[3]<=h*1.55]
        if len(following)!=1:break
        i,row=following[0];nx,ny,nw,nh,_=map(int,row)
        tail=trimmed(mask[ny:ny+nh,nx:nx+nw])
        if tail is None:break
        used.add(i);last_y=ny;last_h=nh;right=max(right,nx+nw);bottom=ny+nh
        joined=[]
        for head in variants:
            height=max(head.shape[0],tail.shape[0])
            for gap in (max(3,round(height*.28)),1):
                # A line may wrap between words or inside '(Repeat)'.
                for align in (0,(height-tail.shape[0])//2):
                    a=np.pad(head,((0,height-head.shape[0]),(0,0)))
                    b=np.pad(tail,((align,height-tail.shape[0]-align),(0,0)))
                    joined.append(np.concatenate((a,np.zeros((height,gap),np.uint8),b),axis=1))
        candidates=[(repeat_suffix(value),value) for value in joined]
        candidates=[(suffix,value) for suffix,value in candidates if suffix and suffix[1]>20]
        if candidates:
            _,value=max(candidates,key=lambda item:item[0][0])
            return value,(x,y,right-x,bottom-y),used
        variants=joined[:8]
    return None


def labels(image,world=False,closing=25):
    w,h=image.size
    # The tracker title starts at x21 in some window captures. x26 clips its W.
    box=(18,round(h*.64),255,round(h*.78)) if world else (110,round(h*.15),650,round(h*.72))
    x0,y0,x1,y1=box
    rgb=np.asarray(image)
    mask=blue(rgb[y0:y1,x0:x1])
    closed=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,closing),np.uint8))
    stats=cv2.connectedComponentsWithStats(closed)[2]
    result=[];consumed=set();rows=stats[1:]
    for index,(x,y,bw,bh,area) in enumerate(rows):
        if index in consumed:continue
        if not (65<=bw<=500 and 7<=bh<=42 and bw/bh>3.5):continue
        if world:
            folded=wrapped_title(mask,rows,index)
            if folded is None:continue
            part,(x,y,bw,bh),used=folded
            suffix=repeat_suffix(part)
            named=named_repeat(part)
            if not named and (not suffix or suffix[1]<20):continue
            consumed.update(used)
            objective=rgb[y0+y+bh+2:min(y0+y+bh+64,h),6:235].astype(np.int16)
            r,g,b=objective.transpose(2,0,1)
            green=(g>130)&(g-r>45)&(g-b>40)
            bright=(objective.min(axis=2)>190)&(objective.max(axis=2)-objective.min(axis=2)<55)
            progress=cv2.resize((bright|green).astype(np.uint8),(115,30),interpolation=cv2.INTER_NEAREST)
            ready=(wolf_complete(rgb[y0+y+bh+2:min(y0+y+bh+64,h),0:235])
                   if named else bool(green.sum()>55))
            result.append(Label((x0+x,y0+y,bw,bh),part,ready,progress,False))
            continue
        part=mask[y:y+bh,x:x+bw]
        part=part.copy()
        # NPC quest links have a blue underline, separate from their glyphs.
        counts=np.count_nonzero(part,axis=1)
        link=bool((counts>part.shape[1]*.75).any())
        # At some capture scales the underline is a separate component, with
        # three empty rows below the glyphs. It is still the same NPC link.
        below=mask[y+bh:min(y+bh+max(5,round(bh*.25)),mask.shape[0]),x:x+bw]
        if below.size and (np.count_nonzero(below,axis=1)>bw*.9).any():link=True
        for row in range(max(1,round(bh*.7)),bh):
            if counts[row]>bw*.25 and counts[row-1]<bw*.13:
                link=True;part[row:]=0;break
        part[counts>part.shape[1]*.75]=0
        # NPC rows have a separate blue question/exclamation icon before text.
        cols=np.flatnonzero(part.any(axis=0))
        gaps=np.flatnonzero(np.diff(cols)>max(10,bh*.55))
        if len(gaps) and cols[gaps[0]]-cols[0]<bh*.7:
            shift=cols[gaps[0]+1];x+=shift;part=part[:,shift:];bw-=shift
        part=trimmed(part)
        suffix=repeat_suffix(part) if part is not None else None
        if not named_repeat(part) and (suffix is None or suffix[1]<20):continue
        result.append(Label((x0+x,y0+y,bw,bh),part,False,None,link))
    return sorted(result,key=lambda q:q.box[1])


def find(image,name,box,threshold=.82):
    hits=matches(image,template(name),box,threshold,scales=(.95,1,1.05))
    return max(hits,key=lambda hit:hit.score) if hits else None


@dataclass
class Observation:
    world: bool=False
    labels: list=None
    teleport: tuple=None
    complete: tuple=None
    accept: tuple=None
    reward: bool=False
    confirm: tuple=None


def observe(image):
    """Inspect only; never issues input or assumes an absent dialog succeeded."""
    world=find(image,'world',(.38,.94,.59,.99),.80) is not None
    point=lambda hit:(hit.x,hit.y) if hit else None
    if world:
        # Both word and orb must agree; never click a lone blue spell effect.
        word=find(image,'teleport',(.33,.50,.62,.61),.70)
        prefix=False
        if word is None:
            word=find(image,'teleport-prefix',(.33,.50,.56,.61),.76)
            prefix=True
        orb=find(image,'teleport-orb',(.53,.50,.66,.61),.74) if word else None
        teleport=None
        if orb and (100 if prefix else 45)<orb.x-word.x<(175 if prefix else 135) and abs(orb.y-word.y)<25:teleport=(orb.x,orb.y)
        return Observation(world=True,labels=labels(image,True),teleport=teleport)
    gratz=find(image,'gratz',(.20,.18,.80,.43),.80)
    confirm=find(image,'confirm',(.26,.48,.73,.72),.82) if gratz else None
    if gratz:return Observation(labels=[],reward=True,confirm=point(confirm))
    complete=find(image,'complete',(.25,.55,.74,.83),.84)
    accept=find(image,'accept',(.25,.55,.74,.83),.84)
    candidates=labels(image)
    if not candidates and (complete or accept):
        # A blue NPC portrait can bridge to the details title with a 25px
        # closing. Retry a narrower gap only in independently verified details;
        # keep every glyph, the literal suffix, and the selected-name check.
        candidates=labels(image,closing=21)
    if not candidates:return Observation(labels=[])
    return Observation(labels=candidates,complete=point(complete),accept=point(accept))


@dataclass(frozen=True)
class Action:
    kind: str
    point: tuple


class QuestPolicy:
    """Count completed turn-ins, keep identity through dialogs, retry same route."""
    def __init__(self,limit=1,retry_after=90,use_teleport=True):
        self.limit=limit;self.retry_after=retry_after
        self.use_teleport=use_teleport
        self.target=None;self.phase='start';self.completed=0
        self.last_kind=None
        self.last_input=-float('inf');self.last_navigation=-float('inf')
        self.route_pending=False
        self.last_progress=0.;self.progress=None
        self.reward_seen=False;self.reward_missing=0
        self.cycle_active=True
        self.status='Waiting for one visible blue (Repeat) quest in the tracker.'

    @property
    def done(self):return bool(self.limit and self.completed>=self.limit)

    def next(self,obs,now,finish=False):
        if self.done:return None
        if finish and not self.cycle_active:return None
        if not obs.world and (obs.labels or obs.reward or obs.complete or obs.accept):self.route_pending=False
        if self.phase in ('await_reward','reward_close'):
            if obs.reward:
                self.reward_seen=True;self.reward_missing=0
                self.status='Confirming repeatable quest rewards.'
                return Action('confirm',obs.confirm) if obs.confirm and now-self.last_input>=1.5 else None
            if self.reward_seen:
                self.reward_missing+=1
                if self.reward_missing<2:return None
                self.completed+=1;self.phase='reaccept';self.reward_seen=False;self.cycle_active=False
                self.status=f'Confirmed completed repeats: {self.completed}.'
                if self.done or finish:return None
            elif now-self.last_input<8:
                self.status='Waiting for the quest reward screen.'
                return None
            else:
                self.status='Waiting for verified rewards; no additional quest will be accepted yet.'
                same=[q for q in (obs.labels or []) if same_title(self.target,q.mask)]
                return Action('complete',obs.complete) if len(same)==1 and obs.complete else None
        # Teleport has its own explicit word + orb + world-screen checks. Do
        # not hold it behind the longer navigation/menu debounce.
        teleport_ready=(self.use_teleport and self.route_pending and obs.world and obs.teleport
                        and now-self.last_navigation<60)
        cooldown=(.35 if teleport_ready and self.last_kind in ('follow','return')
                  else (.75 if self.last_kind in ('quest','accept','confirm') else 1.5))
        if now-self.last_input<cooldown:return None
        candidates=obs.labels or []
        if self.target is None:
            npc_link=(not obs.world and len(candidates)==1 and candidates[0].link
                      and not obs.complete and not obs.accept and not obs.reward)
            if len(candidates)!=1 or not (obs.world or npc_link):
                self.status='Show one blue (Repeat) quest in the tracker or NPC list to begin.'
                return None
            self.target=candidates[0].mask.copy();self.last_progress=now
        matches_=[q for q in candidates if same_title(self.target,q.mask)]
        if obs.world:
            if len(matches_)!=1:
                if candidates:self.route_pending=False
                self.status='Waiting for the same repeatable quest to be readable.'
                return None
            if teleport_ready:
                self.status='Using the quest Teleport prompt.'
                return Action('teleport',obs.teleport)
            quest=matches_[0]
            if self.progress is None or np.mean(self.progress!=quest.progress)>.025:
                self.last_progress=now;self.progress=quest.progress
            if quest.ready and (self.phase!='returning' or now-self.last_navigation>=15):
                self.status='Objective finished; returning to the quest NPC.'
                return Action('return',quest.point)
            if self.phase in ('start','reaccept','details') or now-max(self.last_progress,self.last_navigation)>=self.retry_after:
                self.status='Following the repeatable quest to its objective.'
                return Action('follow',quest.point)
            self.status='Working on the quest; waiting for its objective to turn green.'
            return None
        if len(matches_)!=1:
            self.status=('A repeat quest is visible, but its name does not match the selected quest; rechecking.'
                         if candidates else 'Waiting for the matching repeatable quest menu.')
            return None
        if obs.complete:
            self.status='Completing the repeatable quest.'
            return Action('complete',obs.complete)
        if obs.accept:
            self.status='Accepting the same repeatable quest again.'
            return Action('accept',obs.accept)
        if matches_[0].link:
            if self.last_kind=='quest' and now-self.last_input<3:
                self.status='Waiting for the selected quest details to open.'
                return None
            self.status='Opening the repeatable quest in the NPC list.'
            return Action('quest',matches_[0].point)
        self.status='Waiting for the quest Accept or Complete button to be readable.'
        return None

    def sent(self,action,now):
        self.last_input=now
        self.last_kind=action.kind
        if action.kind not in ('follow','return'):self.route_pending=False
        if action.kind in ('follow','return','teleport'):
            self.last_navigation=now
            self.route_pending=action.kind!='teleport'
            if action.kind!='teleport':self.phase='returning' if action.kind=='return' else 'working'
        elif action.kind=='quest':self.phase='details'
        elif action.kind=='accept':self.phase='start';self.progress=None;self.last_progress=now;self.cycle_active=True
        elif action.kind=='complete':self.phase='await_reward';self.reward_seen=False;self.reward_missing=0
        elif action.kind=='confirm':self.phase='reward_close'


class QuestRunner:
    def __init__(self,adb,cfg,control,emit=lambda *args:None):
        cv2.setNumThreads(2)
        self.adb=adb;self.cfg=cfg;self.control=control;self.emit=emit
        self.last_image=None
        self.policy=QuestPolicy(cfg.get('quest_runs',1),cfg.get('quest_retry',90),cfg.get('quest_teleport',True))

    def run(self):
        travel='use Teleport when offered' if self.policy.use_teleport else 'walk and ignore Teleport prompts'
        self.emit('log',f'Repeatable quests: follow the blue (Repeat) quest, {travel}, and verify each reward. F8 pauses; F9 stops.')
        pending=None;last_status=None;last_log=0;reported=0;identified=False
        rewards=RewardReadings()
        while not self.policy.done:
            was_paused=self.control.paused.is_set();self.control.check()
            if self.policy.target is None or not self.policy.cycle_active:self.control.check_boundary()
            if was_paused:pending=None
            captured=time.monotonic()
            try:
                try:native=self.adb.screenshot_raw() if hasattr(self.adb,'screenshot_raw') else self.adb.screenshot()
                except DeviceError:
                    captured=time.monotonic();native=self.adb.screenshot()
            except DeviceError as exc:
                pending=None;self.emit('log',f'Quest capture unavailable; retrying: {exc}')
                self.control.wait(2);continue
            capture_ms=round((time.monotonic()-captured)*1000)
            image=normalized(native);self.last_image=image
            obs=observe(image);now=self.control.active_time()
            if obs.reward and self.policy.phase in ('await_reward','reward_close'):
                rewards.observe(read_rewards(image))
            action=self.policy.next(obs,now,finish=self.control.finish_requested)
            if self.policy.target is not None and not identified:
                self.emit('quest_identity',self.policy.target.copy());identified=True
            if self.control.preview.is_set():self.emit('image',image)
            if self.policy.completed!=reported:
                reported=self.policy.completed;self.emit('log',f'Completed repeatable quests: {reported}. Reward screen verified.')
                amounts=rewards.totals()
                self.emit('quest_rewards',amounts)
                self.emit('log','Rewards read: '+', '.join(f'{key.replace("_"," ")}: {value if value is not None else "unknown"}' for key,value in amounts.items())+'.')
                self.emit('quest_count',reported)
                rewards=RewardReadings()
            if not self.policy.cycle_active:self.control.check_boundary()
            if self.policy.status!=last_status or now-last_log>=20:
                self.emit('log',self.policy.status);last_status=self.policy.status;last_log=now
                self.emit('stage',self.policy.status)
            # Menus/quest rows need two agreeing screens. Teleport can act on
            # its first fresh frame: its animated word AND orb were recognized,
            # on the world screen, after this runner selected the quest route.
            confirmed=action and (action.kind=='teleport' or
                (pending and action.kind==pending.kind and np.linalg.norm(np.subtract(action.point,pending.point))<22))
            if confirmed and time.monotonic()-captured<1.5:
                if self.control.paused.is_set():pending=None;continue
                self.control.check()
                if not self.policy.cycle_active:self.control.check_boundary()
                x,y=action.point
                input_started=time.monotonic()
                self.adb.tap(round(x*native.width/image.width),round(y*native.height/image.height))
                self.policy.sent(action,self.control.active_time())
                self.emit('log',f'Quest action: {action.kind} (capture {capture_ms} ms, input {round((time.monotonic()-input_started)*1000)} ms).')
                pending=None
            else:pending=action
            self.control.wait(.10 if now-self.policy.last_navigation<15 else .25)
        self.emit('log',f'Quest run finished: {self.policy.completed} confirmed repeats.')
