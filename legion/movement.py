"""Observe camera movement after input; a sent tap is never an escape verdict."""
import numpy as np


class MovementVerifier:
    def __init__(self):
        self.pending=None
        self.unverified_since=None

    def started(self,plan,now):
        if plan.purpose=='gather':return
        if self.pending is not None or plan.screen_to_map is None or plan.destination is None:return
        matrix=plan.screen_to_map.copy()
        origin=matrix@np.array([*plan.anchor,1.])
        target=matrix@np.array([*plan.destination,1.])
        self.pending=dict(matrix=matrix,origin=origin,target=target,at=now,confirmations=0,purpose=plan.purpose)

    def observe(self,plan,now):
        pending=self.pending
        if pending is None:return None
        if now-pending['at']>3:
            self.pending=None
            if pending['purpose']=='escape':self.unverified_since=pending['at']
            return 'Movement unverified: no sustained camera motion toward the escape target; damage avoidance is unverified.'
        if now-pending['at']<.15 or plan.screen_to_map is None:return None
        position=plan.screen_to_map@np.array([*plan.anchor,1.])
        delta=position-pending['origin'];direction=pending['target']-pending['origin']
        scale=np.linalg.norm(pending['matrix'][:,0])
        along=np.dot(delta,direction)/max(1,np.linalg.norm(direction))/scale
        cosine=np.dot(delta,direction)/max(1,np.linalg.norm(delta)*np.linalg.norm(direction))
        pending['confirmations']=pending['confirmations']+1 if along>=25 and cosine>=.6 else 0
        if pending['confirmations']<2:return None
        self.pending=None
        self.unverified_since=None
        return 'Movement observed: camera moved toward the escape target on two frames; full-party clearance and damage avoidance remain unverified.'
