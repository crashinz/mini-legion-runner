"""Local run metrics and wall-clock stop limits; no game input."""
import base64
import copy
from datetime import datetime, timedelta
import io
import json
import threading
import time
import uuid

import numpy as np
from PIL import Image

REWARDS=('rep','bound_gold','blue_crystals')
UNCHANGED=object()


def reward_defaults(row):
    # Migrate earlier history without inventing rewards for old turn-ins.
    for key in REWARDS:
        for field,value in ((key,0),(key+'_known',0),(key+'_per_turn',None),
                            ('cycle_'+key,0),('cycle_'+key+'_known',0)):
            row.setdefault(field,value)
    return row


def duration(seconds):
    seconds=max(0,int(seconds))
    return f'{seconds//3600:02}:{seconds//60%60:02}:{seconds%60:02}'


def timer_seconds(config, now=None):
    mode=config.get('stop_mode','Off')
    if mode=='Off':return None
    if mode=='After minutes':
        minutes=float(config.get('stop_minutes',60))
        if not np.isfinite(minutes) or not 1<=minutes<=10080:
            raise ValueError('Choose a timer from 1 to 10,080 minutes.')
        return minutes*60
    if mode=='At clock time':
        try:
            hour,minute=map(int,config.get('stop_clock','23:00').split(':'))
            if not (0<=hour<=23 and 0<=minute<=59):raise ValueError()
        except (ValueError,AttributeError):raise ValueError('Enter a local clock time as HH:MM (24-hour).')
        now=now or datetime.now()
        target=now.replace(hour=hour,minute=minute,second=0,microsecond=0)
        if target<=now:target+=timedelta(days=1)
        return target.timestamp()-now.timestamp()
    raise ValueError('Choose Off, After minutes, or At clock time.')


def encode_title(mask):
    output=io.BytesIO();Image.fromarray(mask.astype('uint8')).save(output,format='PNG')
    return base64.b64encode(output.getvalue()).decode('ascii')


def decode_title(text):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(text))).convert('L'))


class History:
    def __init__(self,path):
        self.path=path;self.lock=threading.RLock();self.error=None
        self.data={'version':1,'quests':[],'sessions':[]}
        try:
            if path.exists():
                loaded=json.loads(path.read_text(encoding='utf-8'))
                if loaded.get('version')!=1 or not isinstance(loaded['quests'],list) or not isinstance(loaded['sessions'],list):
                    raise ValueError('Unrecognized history format')
                for q in loaded['quests']:
                    reward_defaults(q)
                    if not isinstance(q['id'],str) or not isinstance(q['label'],str):raise ValueError('Invalid quest identity')
                    mask=decode_title(q['title'])
                    if mask.ndim!=2 or not 1<=mask.shape[0]<=100 or not 1<=mask.shape[1]<=1000:raise ValueError('Invalid captured quest title')
                    for key in ('completed','rep','rep_known','cycles','cycle_seconds','cycle_rep','cycle_rep_known'):
                        if not isinstance(q[key],(int,float)) or not np.isfinite(q[key]) or q[key]<0:raise ValueError('Invalid quest totals')
                    for currency in REWARDS:
                        if q[currency+'_per_turn'] is not None and (not isinstance(q[currency+'_per_turn'],int) or not 0<=q[currency+'_per_turn']<=1000000):raise ValueError('Invalid quest reward')
                        for field in (currency,currency+'_known','cycle_'+currency,'cycle_'+currency+'_known'):
                            if not isinstance(q[field],(int,float)) or not np.isfinite(q[field]) or q[field]<0:raise ValueError('Invalid reward totals')
                for s in loaded['sessions']:
                    reward_defaults(s)
                    for key in ('started','label','completed','elapsed','rep','rep_known','activity','reason'):s[key]
                self.data=loaded
        except Exception as exc:
            self.error=f'History could not be loaded; original file preserved: {exc}'

    def save(self):
        with self.lock:
            if self.error:return
            try:
                self.path.parent.mkdir(parents=True,exist_ok=True)
                temp=self.path.with_suffix('.tmp')
                temp.write_text(json.dumps(self.data,indent=2),encoding='utf-8');temp.replace(self.path)
            except OSError as exc:self.error=f'History could not be saved: {exc}'

    def identify(self,mask):
        from .quests import same_title
        with self.lock:
            matching=[q for q in self.data['quests'] if same_title(decode_title(q['title']),mask)]
            if len(matching)==1:return matching[0]['id']
            key=uuid.uuid4().hex
            self.data['quests'].append(reward_defaults(dict(id=key,label=f'Quest {len(self.data["quests"])+1}',
                title=encode_title(mask),rep_per_turn=None,completed=0,rep=0,rep_known=0,
                cycles=0,cycle_seconds=0.,cycle_rep=0,cycle_rep_known=0)))
            self.save();return key

    def rows(self):
        with self.lock:return copy.deepcopy(self.data['quests'])

    def quest(self,key):
        return next(q for q in self.data['quests'] if q['id']==key)

    def edit(self,key,label,rep,*,bound_gold=UNCHANGED,blue_crystals=UNCHANGED):
        if not label.strip():raise ValueError('Enter a quest name.')
        rewards=dict(rep=rep,bound_gold=bound_gold,blue_crystals=blue_crystals)
        for value in rewards.values():
            if value is not UNCHANGED and value is not None and (not isinstance(value,int) or not 0<=value<=1000000):
                raise ValueError('Rewards per turn-in must be whole numbers from 0 to 1,000,000, or blank for unknown.')
        with self.lock:
            self.quest(key).update(label=label.strip()[:100],**{k+'_per_turn':v for k,v in rewards.items() if v is not UNCHANGED});self.save()

    def record(self,key,cycle_seconds,observed=UNCHANGED):
        with self.lock:
            q=self.quest(key);q['completed']+=1
            rewards={key:q[key+'_per_turn'] for key in REWARDS} if observed is UNCHANGED else {key:observed.get(key) for key in REWARDS}
            if observed is not UNCHANGED:
                for currency,value in rewards.items():
                    if value is not None:q[currency+'_per_turn']=value
            for key,value in rewards.items():
                if value is not None:q[key]+=value;q[key+'_known']+=1
            if cycle_seconds is not None and cycle_seconds>0:
                q['cycles']+=1;q['cycle_seconds']+=cycle_seconds
                for key,value in rewards.items():
                    if value is not None:q['cycle_'+key]+=value;q['cycle_'+key+'_known']+=1
            self.save();return rewards


class Session:
    def __init__(self,config,history=None,clock=time.monotonic,wall=None):
        self.lock=threading.RLock();self.clock=clock;self.history=history
        self.started=clock();self.ended=None;self.wall=wall or datetime.now()
        self.activity=config['activity'];self.label=config.get('profile','Dungeon') if self.activity=='Dungeons' else ('Fishing' if self.activity=='Fishing' else 'Waiting for quest')
        self.stop_behavior=config.get('stop_behavior','Finish current')
        if self.stop_behavior not in ('Finish current','Stop immediately'):raise ValueError('Invalid timed stop behavior.')
        seconds=timer_seconds(config,self.wall)
        self.deadline=None if seconds is None else self.started+seconds
        self.stop_at=None if seconds is None else datetime.fromtimestamp(self.wall.timestamp()+seconds)
        self.stage='Starting in 3 seconds';self.detail='';self.completed=0;self.quest_id=None
        self.rep=0;self.rep_known=0;self.cycles=0;self.cycle_seconds=0.
        self.cycle_rep=0;self.cycle_rep_known=0
        self.rewards={key:dict(total=0,known=0,cycle_total=0,cycle_known=0) for key in REWARDS}
        self.last_complete=None;self.paused_at=None;self.paused_seconds=0.
        self.timer_reached=False;self.reason=None
        self.pending_rewards=UNCHANGED

    def expired(self):
        with self.lock:
            if self.deadline is not None and (self.ended if self.ended is not None else self.clock())>=self.deadline:
                self.timer_reached=True
            return self.timer_reached

    @property
    def finish_due(self):return self.expired() and self.stop_behavior=='Finish current'

    @property
    def immediate_due(self):return self.expired() and self.stop_behavior=='Stop immediately'

    def pause(self,paused):
        with self.lock:
            now=self.clock()
            if paused and self.paused_at is None:self.paused_at=now
            if not paused and self.paused_at is not None:
                self.paused_seconds+=now-self.paused_at;self.paused_at=None

    def times(self):
        now=self.ended if self.ended is not None else self.clock()
        elapsed=max(0,now-self.started)
        paused=self.paused_seconds+(max(0,now-self.paused_at) if self.paused_at is not None else 0)
        return elapsed,max(0,elapsed-paused)

    def handle(self,kind,value):
        with self.lock:
            if self.ended is not None:return
            if kind=='stage':self.stage=value
            elif kind=='log':self.detail=value
            elif kind=='quest_identity' and self.quest_id is None and self.history:
                self.quest_id=self.history.identify(value);self.label=self.history.quest(self.quest_id)['label']
            elif kind=='quest_rewards':
                self.pending_rewards={key:value.get(key) for key in REWARDS}
            elif kind in ('count','quest_count','fishing_count') and value>self.completed:
                active=self.times()[1]
                cycle=None if self.last_complete is None else max(0,active-self.last_complete)
                self.last_complete=active;self.completed=value
                if cycle is not None and cycle>0:self.cycles+=1;self.cycle_seconds+=cycle
                if kind=='quest_count' and self.quest_id and self.history:
                    rewards=self.history.record(self.quest_id,cycle,self.pending_rewards)
                    self.pending_rewards=UNCHANGED
                    for key,value in rewards.items():
                        if value is None:continue
                        metric=self.rewards[key];metric['total']+=value;metric['known']+=1
                        if cycle is not None and cycle>0:metric['cycle_total']+=value;metric['cycle_known']+=1
                    self.rep=self.rewards['rep']['total'];self.rep_known=self.rewards['rep']['known']

    def snapshot(self):
        with self.lock:
            elapsed,active=self.times();average=self.cycle_seconds/self.cycles if self.cycles else None
            stage=self.stage
            if self.paused_at is not None and self.ended is None:stage='Paused — '+stage
            timer='Off'
            if self.deadline is not None:
                timer=('Timer reached — finishing current' if self.finish_due else 'Timer reached — stop now') if self.expired() else f'{duration(self.deadline-(self.ended if self.ended is not None else self.clock()))} remaining'
                if self.ended is not None:timer='Limit reached' if self.expired() else 'Run ended before the limit'
            rewards={}
            for key,value in self.rewards.items():
                rewards[key]=value['total'];rewards[key+'_known']=value['known']
                rewards[key+'_hour']=3600*value['cycle_total']/self.cycle_seconds if self.cycles and self.cycles==value['cycle_known'] else None
            return dict(activity=self.activity,label=self.label,stage=stage,detail=self.detail,
                completed=self.completed,elapsed=elapsed,active=active,average=average,
                per_hour=3600/average if average else None,cycles=self.cycles,
                **rewards,timer=timer,stop_at=self.stop_at,reason=self.reason)

    def finish(self,reason):
        with self.lock:
            if self.ended is not None:return
            self.expired();self.ended=self.clock();self.reason=reason;self.stage=reason
            if self.history:
                result=self.snapshot();result['stop_at']=self.stop_at.isoformat() if self.stop_at else None
                result['started']=self.wall.isoformat();result['quest_id']=self.quest_id
                with self.history.lock:
                    self.history.data['sessions'].append(result)
                    self.history.data['sessions']=self.history.data['sessions'][-100:]
                    self.history.save()
