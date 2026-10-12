"""Optional boss positions, stored in map space and reprojected for every click."""
from __future__ import annotations

import heapq
import copy
import json
import math
from functools import lru_cache
import cv2
import numpy as np

from .avoidance import DodgePlan, world_mask, visible_map_ground, choose_destination, prepare_escape_routes, prepare_destination_fields
from .config import assets
from .navigation import map_family


def map_key(config):
    key=config.get('catalog_id','')
    return map_family(key) or key


def boss_positions(config,index):
    family=map_key(config)
    saved=config.get('boss_positions',{}).get(family,{})
    if str(index) in saved:
        # A saved disable or incomplete edit is intentional; never replace it
        # with a bundled preference behind the user's back.
        row=saved[str(index)]
    else:
        row=_recorded_retreats().get(family,{}).get(str(index),{}) if family=='f1004' else {}
    if not isinstance(row,dict) or not row.get('enabled'):
        return None
    required=('escape',) if row.get('escape_only') is True else ('fight','escape')
    if not all(valid_point(row.get(k)) for k in required):
        return None
    options=row.get('escape_options',[])
    if not isinstance(options,(list,tuple)) or not all(valid_point(p) for p in options):
        return None
    return copy.deepcopy(row)


@lru_cache(maxsize=1)
def _recorded_retreats():
    """Bundled world-space preferences, separate from the user's fight setup."""
    path=assets()/'navigation'/'moonclaw-retreats.json'
    if not path.exists():return {}
    data=json.loads(path.read_text(encoding='utf8')).get('profiles',{})
    # Bundled points have no observed connecting route and cannot force a
    # fight position. Invalid asset rows remain unavailable.
    rows=data.get('f1004',{}) if isinstance(data,dict) else {}
    if not isinstance(rows,dict):return {}
    return {'f1004':{key:row for key,row in rows.items()
                     if isinstance(row,dict) and row.get('escape_only') is True and 'route' not in row}}


def valid_point(point):
    return (isinstance(point,(tuple,list)) and len(point)==2 and
            all(isinstance(v,(int,float)) and math.isfinite(v) for v in point))


def record_point(image,point,panel,view):
    if view is None:raise ValueError('Map position could not be verified. Capture clear scenery in the selected dungeon again.')
    x,y=map(round,point)
    allowed=world_mask(image.size,panel)
    if not (0<=x<image.width and 0<=y<image.height) or not allowed[y,x]:
        raise ValueError('Choose open ground outside the game controls and boss panel.')
    if not view.walkable[y,x] or view.background is None or not visible_map_ground(image,view.background,allowed)[y,x]:
        raise ValueError('That point is not verified visible ground. Pick a clear floor patch.')
    return [round(float(v),2) for v in view.screen_to_map@np.array([x,y,1.])]


def grid_route(navigator,start,goal):
    """Eight-way terrain route; diagonal steps cannot cut through wall corners."""
    grid=navigator.grid;cell=navigator.cell_size
    def cell_at(p):return tuple(np.floor(np.array(p)/cell).astype(int))
    first,last=cell_at(start),cell_at(goal)
    def open_cell(p):return 0<=p[0]<grid.shape[1] and 0<=p[1]<grid.shape[0] and bool(grid[p[1],p[0]])
    if not open_cell(first) or not open_cell(last):return None
    queue=[(0.,first)];cost={first:0.};parent={}
    while queue:
        _,here=heapq.heappop(queue)
        if here==last:
            path=[here]
            while path[-1]!=first:path.append(parent[path[-1]])
            return [tuple((np.array(p)+.5)*cell) for p in reversed(path)]+[tuple(goal)]
        for dx,dy in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)):
            nxt=(here[0]+dx,here[1]+dy)
            if not open_cell(nxt):continue
            if dx and dy and (not open_cell((here[0]+dx,here[1])) or not open_cell((here[0],here[1]+dy))):continue
            value=cost[here]+math.hypot(dx,dy)
            if value>=cost.get(nxt,float('inf')):continue
            cost[nxt]=value;parent[nxt]=here
            heapq.heappush(queue,(value+math.dist(nxt,last),nxt))
    return None


def waypoint(image,plan,view,navigator,goal,panel,danger,recorded=None,joystick=False):
    origin=view.screen_to_map@np.array([*plan.anchor,1.])
    route=None
    if recorded:
        # Follow the observed approach in reverse, rather than shortcutting its bends.
        nearest=min(range(len(recorded)),key=lambda i:math.dist(origin,recorded[i]))
        goal_index=min(range(len(recorded)),key=lambda i:math.dist(goal,recorded[i]))
        if nearest>=goal_index:
            route=list(reversed(recorded[goal_index:nearest+1]))+[tuple(goal)]
    if route is None:route=grid_route(navigator,origin,goal)
    if route is None:return None
    inverse=cv2.invertAffineTransform(view.screen_to_map)
    projected=[inverse@np.array([*p,1.]) for p in route]
    # Camera samples can be far apart. Expose intermediate click points on each
    # segment instead of rejecting the reverse route because its samples are
    # offscreen, covered by the panel, or underneath a character.
    dense=[]
    for a,b in zip(projected,projected[1:]):
        dense.extend(np.linspace(a,b,max(2,math.ceil(math.dist(a,b)/18)+1))[:-1])
    projected=dense+projected[-1:]
    allowed=world_mask(image.size,panel)
    # Joystick travel touches only the joystick, so a character covering a
    # mapped waypoint is not an input obstruction. Ground taps still require
    # exposed matching scenery at the actual click location.
    clickable=(cv2.bitwise_and(allowed,view.walkable) if joystick else
               visible_map_ground(image,view.background,allowed) if view.background is not None else np.zeros_like(allowed))
    edge=cv2.distanceTransform((view.walkable>0).astype(np.uint8),cv2.DIST_L2,5)
    ax,ay=plan.anchor
    # Furthest directly reachable visible waypoint; bends are handled on later frames.
    for point in reversed(projected):
        x,y=map(round,point)
        if not (0<=x<image.width and 0<=y<image.height):continue
        if not clickable[y,x] or edge[y,x]<12 or danger[y,x]:continue
        # Match dispatch clearance, including diagonal wall corners. A radial
        # distance of 12px alone can still leave a blocked corner in this square.
        if (x<11 or y<11 or x+11>=image.width or y+11>=image.height or
                not view.walkable[y-11:y+12,x-11:x+12].all()):continue
        distance=math.dist((ax,ay),(x,y))
        if distance>450:continue
        # Match the joystick's per-pixel segment check. Four-pixel sampling
        # could skip a wall corner, select an unusable waypoint repeatedly and
        # prevent consideration of a nearer valid point on the same route.
        line=np.linspace((ax,ay),(x,y),max(2,math.ceil(distance)+1)).round().astype(int)
        if not np.all(view.walkable[line[:,1],line[:,0]]):continue
        return (x,y),clickable
    return None


class PositionController:
    def __init__(self,panel,navigator,profile=None,party_radius=140,gather_enabled=False):
        self.panel=panel;self.navigator=navigator;self.profile=profile
        self.party_radius=party_radius
        self.phase='fight' if profile and profile.get('escape_only') is not True else 'idle'
        self.warning_at=None;self.hazard=None;self.hazard_matrix=None
        self.auto_goal=None;self.arrived_at=None;self.phase_at=None
        self.input_episode_at=None
        self.escape_source_at=None
        self.escape_fallback=False
        self.trail=GoTrail()
        self.route_checked=False
        self.route_note=None
        self.prepared_profile=None
        self.gather_enabled=gather_enabled
        self.last_escape_direction=None;self.last_escape_input=None;self.gather_at=None
        self.escape_episode_direction=None
        self.fight_input_seconds=0.
        self.return_clear_since=None;self.return_checked_at=None
        self.steering_stopped_at=None
        self.planning_sample=None
        self.planning_intervals=[]

    def retreat_expired(self,now,hold=False):
        """Old route memory alone must not keep issuing movement forever."""
        return (self.phase=='escape' and self.phase_at is not None and self.warning_at is not None
                and now-self.phase_at>=(8 if hold else 6) and now-self.warning_at>=2.5)

    def retreat_wait(self,plan,now):
        # An unconfirmed current warning still blocks quiet skull inspection.
        if plan.state=='checking':return plan
        holding=not self.retreat_expired(now,hold=True)
        return DodgePlan('holding' if holding else 'clear',plan.danger,plan.anchor,
            reason=('Retreat movement remains unverified; releasing input while watching for a fresh route.' if holding else
                    'Old retreat ended; movement released to existing Auto. Forced return remains unverified.'),
            party=plan.party,screen_to_map=plan.screen_to_map)

    def check_movement(self,plan,now,unverified_since,latest_confirmation=None):
        """Retire an unsuccessful old route, without claiming the hazard safe."""
        if self.phase!='escape':return plan
        failed=(unverified_since is not None and self.phase_at is not None and unverified_since>=self.phase_at)
        # An unavailable control or map may prevent the first input entirely.
        # Its window starts with the original warning pixels: delayed planning
        # must not grant a late first input. Later flashes keep their existing
        # freshness veto below; started retreats retain progress verification.
        first_source=self.escape_source_at if self.escape_source_at is not None else self.phase_at
        unstarted=(self.phase_at is not None and first_source is not None and now-first_source>=3 and
                   (self.last_escape_input is None or self.last_escape_input<self.phase_at))
        # Fresh unmapped evidence still vetoes cancellation, but cannot renew
        # the old hazard's geometry or its own source timestamp by repetition.
        recent=(latest_confirmation is not None and 0<=now-latest_confirmation<2.5)
        if ((failed or unstarted) and self.warning_at is not None and
                now-self.warning_at>=2.5 and not recent):
            if self.steering_stopped_at is None:self.steering_stopped_at=now
        return self.retreat_wait(plan,now) if self.steering_stopped_at is not None else plan

    def return_area_clear(self,image,view,observed,now):
        """Require visible, quiet ground at the old hazard, not just at the leader."""
        if self.return_checked_at is None or now-self.return_checked_at>.75:
            self.return_clear_since=None
        self.return_checked_at=now
        if view is None or self.hazard is None or view.background is None:
            self.return_clear_since=None;return False
        transform=cv2.invertAffineTransform(view.screen_to_map)@np.vstack((self.hazard_matrix,[0,0,1]))
        region=cv2.warpAffine(self.hazard,transform,image.size,flags=cv2.INTER_NEAREST)>0
        allowed=world_mask(image.size,self.panel)>0
        expected=np.count_nonzero(self.hazard)*abs(float(np.linalg.det(transform[:,:2])))
        visible=region&allowed
        # An offscreen/covered hazard cannot establish that it has ended.
        if expected<1 or visible.sum()<expected*.6:
            self.return_clear_since=None;return False
        from .avoidance import colour_distance
        floor=(colour_distance(np.asarray(image),view.background)<30)&(view.walkable>0)
        blocked=(observed is not None and np.count_nonzero((observed>0)&visible)>60)
        if blocked or np.count_nonzero(floor&visible)<visible.sum()*.6:
            self.return_clear_since=None;return False
        if self.return_clear_since is None:self.return_clear_since=now
        return now-self.return_clear_since>=1.5

    def input_sent(self,plan,now,duration=0.):
        if plan.purpose=='fight':
            self.fight_input_seconds+=max(0.,duration)
        if plan.purpose!='escape' or plan.screen_to_map is None or plan.destination is None:return
        vector=plan.screen_to_map[:,:2]@(np.array(plan.destination)-plan.anchor)
        if np.linalg.norm(vector)<1:return
        self.last_escape_direction=vector/np.linalg.norm(vector)
        if self.escape_episode_direction is None:self.escape_episode_direction=self.last_escape_direction.copy()
        self.last_escape_input=now

    def gather(self,plan,view,danger,now):
        if (not self.gather_enabled or not plan.leader_verified or self.last_escape_input is None or
                now-self.last_escape_input>3 or self.phase!='escape' or self.warning_at is None or
                not 0<=now-self.warning_at<2.5 or
                self.gather_at is not None and now-self.gather_at>=1.2):return None
        x,y=plan.anchor
        clearance=cv2.distanceTransform((danger==0).astype(np.uint8),cv2.DIST_L2,5)
        if not view.walkable[y,x] or clearance[y,x]<45:return None
        direction=cv2.invertAffineTransform(view.screen_to_map)[:,:2]@self.last_escape_direction
        direction=direction/np.linalg.norm(direction)
        ys,xs=np.where(danger>0)
        if not len(xs) or np.dot(np.array([x-xs.mean(),y-ys.mean()]),direction)<=0:return None
        ray=np.rint(np.array([x,y])+np.arange(1,101)[:,None]*direction).astype(int)
        h,w=danger.shape
        inside=(ray[:,0]>=0)&(ray[:,0]<w)&(ray[:,1]>=0)&(ray[:,1]<h)
        outside=np.flatnonzero(~inside)
        if len(outside):ray=ray[:outside[0]]
        if not len(ray):return None
        blocked=np.flatnonzero(view.walkable[ray[:,1],ray[:,0]]==0)
        if not len(blocked):return None
        if danger[ray[:blocked[0],1],ray[:blocked[0],0]].any():return None
        if self.gather_at is None:self.gather_at=now
        return DodgePlan('candidate',danger,plan.anchor,plan.anchor,
            'Leader is clear beside a mapped edge; continuing brief joystick steering to gather followers.',
            plan.party,False,view.walkable,None,view.screen_to_map,'gather',True,tuple(direction),
            gather_until=min(self.gather_at+1.2,self.warning_at+2.5))

    def continue_escape(self,image,plan,view,danger,preferred,reason,*,clearance=None):
        """Replan an insufficient intermediate step from current formation/map."""
        if not plan.leader_verified or not danger.any():return None
        allowed=world_mask(image.size,self.panel)
        clickable=(None if self.gather_enabled else visible_map_ground(image,view.background,allowed)
                   if view.background is not None else np.zeros_like(allowed))
        target=None;whole_party_clear=False;fallback_routes=None;fallback_retained=True
        prepared_fields=None
        if self.gather_enabled:
            # The joystick stops up to45px before its endpoint. A point that
            # only projects the party clear at exact arrival can become many
            # shorter contacts while lagging followers remain exposed. Prefer
            # a current terrain route that clears the observed formation even
            # at that stopping point; never lengthen the contact's allowance.
            if clearance is None:
                clearance=cv2.distanceTransform((danger==0).astype(np.uint8),cv2.DIST_L2,5)
            # All three ordered queries below use the same current pixels,
            # terrain and hazard. Reuse their fields within this call only.
            prepared_fields=prepare_destination_fields(image,allowed,danger,view.walkable,
                clickable,clearance=clearance)
            points,distances=prepare_escape_routes(view.walkable,plan.anchor,image.size)
            scale=float(np.linalg.norm(view.screen_to_map[:,0]))
            interval=max(self.planning_intervals,default=0.)
            minimum=45+480*interval/scale if math.isfinite(scale) and scale>0 else float('inf')
            forward=np.ones(len(points),dtype=bool)
            direction=np.asarray(preferred)-plan.anchor
            if np.linalg.norm(direction)>1:
                # An extension continues away along the accepted retreat;
                # a new shortest ray must not reverse toward the old threat.
                forward&=(points-np.asarray(plan.anchor))@direction>0
            if self.escape_episode_direction is not None:
                initial=cv2.invertAffineTransform(view.screen_to_map)[:,:2]@self.escape_episode_direction
                forward&=(points-np.asarray(plan.anchor))@initial>0
                fallback_retained=np.dot(direction,initial)>0
            fallback_routes=(points[forward],distances[forward])
            longer=forward&(distances>=minimum)
            complete=longer&self.arrival_clear(points,plan,view,clearance)
            retained=bool(fallback_retained and math.dist(preferred,plan.anchor)>=minimum and
                          self.arrival_clear(np.asarray([preferred]),plan,view,clearance)[0])
            target,whole_party_clear=choose_destination(image,allowed,danger,plan.anchor,
                plan.party,self.party_radius,view.walkable,clickable,tuple(preferred),
                routes=(points[complete],distances[complete]),retain_preferred=retained,
                prepared_fields=prepared_fields)
            if target is None:
                # Preserve useful partial progress when full clearance is not
                # visible. Prefer a route long enough for the observed cadence
                # before falling back to a shorter terrain-bounded step.
                target,whole_party_clear=choose_destination(image,allowed,danger,plan.anchor,
                    plan.party,self.party_radius,view.walkable,clickable,tuple(preferred),
                    routes=(points[longer],distances[longer]),retain_preferred=False,
                    prepared_fields=prepared_fields)
        # The joystick cannot dispatch a route shorter than 35px. Retaining
        # that completed preference can otherwise repeatedly select the same
        # unusable endpoint while a follower still needs a farther escape.
        preferred=tuple(preferred) if not self.gather_enabled or math.dist(preferred,plan.anchor)>=35 else None
        if target is None:
            # A narrow corridor can still require a useful partial step. Keep
            # the original terrain/formation-progress admission for that case.
            target,whole_party_clear=choose_destination(image,allowed,danger,plan.anchor,
                plan.party,self.party_radius,view.walkable,clickable,preferred,
                routes=fallback_routes,retain_preferred=fallback_retained,
                prepared_fields=prepared_fields)
        if target is None:return None
        self.escape_fallback=True
        self.auto_goal=view.screen_to_map@np.array([*target,1.])
        return DodgePlan('candidate',danger,plan.anchor,target,reason,
            plan.party,whole_party_clear,view.walkable,clickable,view.screen_to_map,
            leader_verified=True,automatic_target=True)

    def arrival_clear(self,points,plan,view,clearance):
        """Actual formation margins at the joystick's45px stopping reserve."""
        points=np.asarray(points,dtype=float).reshape(-1,2)
        delta=points-np.asarray(plan.anchor)
        distance=np.linalg.norm(delta,axis=1)
        travel=delta*(np.maximum(0,distance-45)/np.maximum(distance,1))[:,None]
        good=np.ones(len(points),dtype=bool)
        h,w=clearance.shape
        for index,body in enumerate((plan.anchor,*plan.party)):
            shifted=np.rint(travel+body).astype(int)
            inside=(shifted[:,0]>=0)&(shifted[:,0]<w)&(shifted[:,1]>=0)&(shifted[:,1]<h)
            values=np.zeros(len(points),dtype=bool)
            x,y=shifted[inside].T
            margin=(self.party_radius if index==0 else max(90,self.party_radius))+45
            values[inside]=(view.walkable[y,x]>0)&(clearance[y,x]>=margin)
            good&=values
        return good

    def update(self,image,plan,view,now,warning_seen=None,observed_warning=None,captured=None):
        # Cadence only requests farther geometry; it never grants input age or
        # contact time. Source duplicates/outages cannot manufacture a regular
        # interval. Three recent valid samples cover ordinary cadence jitter.
        source=now if captured is None else captured
        if view is not None and plan.leader_verified and 0<=now-source<=.4:
            previous=self.planning_sample
            if previous is None or source>previous[0]:
                if previous is not None:
                    gap=now-previous[1]
                    if 0<gap<=.65 and 0<source-previous[0]<=.65:
                        self.planning_intervals=(self.planning_intervals+[gap])[-3:]
                    else:self.planning_intervals=[]
                self.planning_sample=(source,now)
        else:
            self.planning_sample=None;self.planning_intervals=[]
        if view is None or self.navigator is None:
            self.return_clear_since=None
            if self.phase=='escape':self.arrived_at=None
            return self.retreat_wait(plan,now) if self.steering_stopped_at is not None else plan
        confirmed=plan.state in ('candidate','blocked') and plan.danger.any()
        observed_at=min(now,warning_seen) if warning_seen is not None else now
        # Compare source times: a new flash may finish analysis after the old
        # route is cancelled even though its pixels predate that cancellation.
        if confirmed and self.steering_stopped_at is not None and observed_at<=self.warning_at:
            return self.retreat_wait(plan,now)
        # A retained mask is not a new cast and cannot restart an expired route.
        if confirmed and self.warning_at is not None and observed_at<=self.warning_at and self.retreat_expired(now):
            confirmed=False
        if not self.route_checked and not self.profile:
            if confirmed:
                self.route_checked=True
                learned=self.prepared_profile or self.trail.positions()
                if learned:
                    here=view.screen_to_map@np.array([*plan.anchor,1.])
                    scale=float(np.linalg.norm(view.screen_to_map[:,0]))
                    if math.dist(here,learned['fight'])>80*scale:learned=self.trail.positions()
                if learned:
                    self.profile=learned
                    self.route_note='Go approach recorded: using the position about three seconds before arrival as the escape destination.'
                else:self.route_note='Go approach was too short or unclear; using verified automatic escape planning.'
            elif plan.state=='clear':
                self.trail.observe(view,plan.anchor,now)
                prepared=self.trail.positions()
                if prepared:self.prepared_profile=prepared
        if confirmed:
            self.return_clear_since=None
            # A later cue must not inherit an exhausted input budget. Source
            # gaps can also be sparse observations of one cast, so renewing
            # input permission must not restart the old route or its timer.
            new_episode=self.warning_at is not None and observed_at-self.warning_at>=2.5
            if self.phase!='escape' or self.retreat_expired(now) or self.steering_stopped_at is not None:
                self.phase_at=now;self.input_episode_at=now;self.arrived_at=None;self.gather_at=None
                self.planning_intervals=[]
                self.escape_source_at=observed_at
                self.escape_episode_direction=None
                self.escape_fallback=False;self.auto_goal=None
                self.steering_stopped_at=None
            elif new_episode:
                self.input_episode_at=now
                self.escape_episode_direction=None
                if self.profile and self.profile.get('escape_only') is True:
                    # A later source-separated warning re-evaluates recorded
                    # preferences against its new footprint. Within one threat,
                    # keep a chosen automatic fallback instead of reversing it.
                    self.escape_fallback=False;self.auto_goal=None
            self.phase='escape'
            # Retained flicker evidence may steer through a brief off phase,
            # but must not restart the follower hold on every remembered frame.
            # An older observation cannot rewind the latest source clock and
            # manufacture a quiet gap before a subsequent confirmation.
            self.warning_at=max(self.warning_at,observed_at) if self.warning_at is not None else observed_at
            self.hazard=plan.danger.copy();self.hazard_matrix=view.screen_to_map.copy()
            # A fresh/retained confirmed threat must not inherit arrival at an
            # earlier, smaller footprint's waypoint.
            self.arrived_at=None
            if self.auto_goal is None and plan.destination is not None:
                self.auto_goal=view.screen_to_map@np.array([*plan.destination,1.])
            gathering=self.gather(plan,view,plan.danger,now)
            if gathering is not None:return gathering
            if (not self.profile or self.escape_fallback) and plan.destination is not None:
                # The automatic planner has already verified this frame's terrain,
                # visible floor and party clearance. Re-running A* toward the same
                # destination delays the first input without adding evidence.
                self.auto_goal=view.screen_to_map@np.array([*plan.destination,1.])
                return plan
        elif self.phase=='escape':
            learned=(not self.profile or self.profile.get('source')=='Go-route' or
                     self.profile.get('escape_only') is True)
            eligible_return=now-self.warning_at>=2.5 and now-self.phase_at>=(3. if learned else 6.)
            # During the mandatory retreat, comparing the whole former hazard
            # with the floor cannot permit a return. Keep that work out of the
            # movement deadline during its first seconds. Start confirmation
            # early enough to preserve the existing six-second return minimum.
            if now-self.phase_at>=(1. if learned else 3.5):
                quiet=self.return_area_clear(image,view,observed_warning if observed_warning is not None else plan.danger,now)
            else:
                self.return_clear_since=None;self.return_checked_at=now;quiet=False
            if quiet and eligible_return:
                # A learned approach supplies an escape preference, not an
                # instruction to drag the party back to its old fighting spot.
                # Release to existing Auto once the former hazard is visibly
                # quiet; escape-only preferences behave the same way. Explicit
                # saved fight positions keep their behavior.
                self.phase='idle' if learned else 'fight'
                self.phase_at=now;self.input_episode_at=now;self.arrived_at=None;self.auto_goal=None
                self.escape_fallback=False
                self.fight_input_seconds=0.
                self.steering_stopped_at=None
        if self.steering_stopped_at is not None:return self.retreat_wait(plan,now)
        if self.phase=='escape' and not confirmed and not plan.leader_verified:
            # A previously safe endpoint cannot locate the leader on this
            # frame. Release remembered movement until actual coordinates
            # recover; neither this pause nor recovery renews warning clocks.
            self.arrived_at=None
            return self.retreat_wait(plan,now)
        danger=plan.danger.copy()
        formation_clear=False
        clearance=None
        if self.phase=='escape' and self.hazard is not None:
            # Recheck the current formation before honoring an earlier arrival.
            # A follower can lag behind or a later pulse can expand the hazard.
            old=np.vstack((self.hazard_matrix,[0,0,1]))
            fresh=np.vstack((view.screen_to_map,[0,0,1]))
            transform=np.linalg.inv(fresh)@old
            danger=cv2.warpAffine(self.hazard,transform[:2],image.size,flags=cv2.INTER_NEAREST)
            if plan.leader_verified and danger.any():
                clearance=cv2.distanceTransform((danger==0).astype(np.uint8),cv2.DIST_L2,5)
                x,y=plan.anchor
                formation_clear=(view.walkable[y,x] and clearance[y,x]>=self.party_radius+45 and
                    all(clearance[py,px]>=max(90,self.party_radius)+45 for px,py in plan.party))
            if not formation_clear:self.arrived_at=None
            elif self.arrived_at is None:self.arrived_at=now
        settled=(self.phase=='escape' and self.arrived_at is not None and now-self.arrived_at>1.2)
        if not confirmed and (settled or self.retreat_expired(now)):
            # Failure to see the old hazard clear blocks a forced return. It is
            # not permission to chase its escape point back and forth forever.
            # A brief park is justified only by actual observed formation
            # clearance and a still-recent hazard. An expired or unverified
            # route never authorizes centred input that suppresses combat.
            if plan.state=='checking':return plan
            holding=not self.retreat_expired(now,hold=True)
            park=(holding and settled and formation_clear and self.last_escape_input is not None and
                  0<=now-self.warning_at<2.5)
            return DodgePlan('holding' if holding else 'clear',danger if park else plan.danger,plan.anchor,
                reason=('Observed formation is clear; briefly parking while the recent warning finishes.' if park else
                        'Retreat input released; continuing to observe the unverified warning window.' if holding else
                        'Old retreat ended; movement released to existing Auto. Forced return remains unverified.'),
                party=plan.party,mapped_ground=view.walkable if park else None,
                screen_to_map=view.screen_to_map,purpose='wait' if park else 'escape',
                leader_verified=bool(park),current_formation_clear=bool(park))
        if self.phase=='idle' or (self.phase=='fight' and plan.state!='clear'):return plan
        goal=(self.profile.get(self.phase) if self.profile and not self.escape_fallback else self.auto_goal)
        if goal is None:return plan
        if self.phase_at is None:self.phase_at=now;self.input_episode_at=now
        gathering=self.gather(plan,view,danger,now)
        if gathering is not None:return gathering
        inverse=cv2.invertAffineTransform(view.screen_to_map)
        if self.phase=='escape':
            options=[goal]
            if self.profile and not self.escape_fallback:
                # These are independent observed destinations, not invented
                # route segments. waypoint() still finds and checks terrain.
                options.extend(self.profile.get('escape_options',[]))
                if self.profile.get('escape_only') is True:
                    # The same boss can be pulled outside or fought inside its
                    # arena. Prefer the nearer usable endpoint in this camera,
                    # rather than always walking toward the first recording.
                    origin=view.screen_to_map@np.array([*plan.anchor,1.])
                    options.sort(key=lambda point:math.dist(origin,point))
            if self.profile and self.profile.get('route') and not self.escape_fallback:
                route=self.profile['route']
                at=min(range(len(route)),key=lambda i:math.dist(goal,route[i]))
                options+=list(reversed(route[:at]))
            if clearance is None:
                clearance=cv2.distanceTransform((danger==0).astype(np.uint8),cv2.DIST_L2,5)
            goal=None
            for option in options:
                x,y=np.rint(inverse@np.array([*option,1.])).astype(int)
                inside=0<=x<image.width and 0<=y<image.height
                progressing=(inside and self.escape_fallback and math.dist((x,y),plan.anchor)>=60 and
                             clearance[y,x]>=clearance[plan.anchor[1],plan.anchor[0]]+40)
                if not inside or clearance[y,x]>=self.party_radius+45 or progressing:
                    goal=option;break
            if goal is None:
                # A recorded point is only a preference, not a safety certificate.
                if confirmed and plan.destination is not None:
                    self.escape_fallback=True
                    self.auto_goal=view.screen_to_map@np.array([*plan.destination,1.])
                elif not confirmed and not formation_clear:
                    # A first progressive escape may intentionally fall short
                    # of full-party clearance. On a flash-off frame, rejecting
                    # that old endpoint must not prevent a farther fresh route.
                    # Expiry was checked above; this does not renew its clocks.
                    preferred=inverse@np.array([*options[0],1.])
                    continued=self.continue_escape(image,plan,view,danger,preferred,
                        'Continuing beyond an insufficient intermediate retreat point; verifying follower clearance after movement.',clearance=clearance)
                    if continued is not None:return continued
                return plan if confirmed else DodgePlan('blocked',danger,plan.anchor,reason='Retreat positions remain too close to the warning; awaiting a verified escape.',party=plan.party,screen_to_map=view.screen_to_map)
        target=inverse@np.array([*goal,1.])
        distance=math.dist(target,plan.anchor)
        automatic=(not self.profile or self.escape_fallback or self.profile.get('source')=='Go-route')
        scale=float(np.linalg.norm(view.screen_to_map[:,0]))
        minimum=(45+480*max(self.planning_intervals,default=0.)/scale
                 if math.isfinite(scale) and scale>0 else float('inf'))
        if (self.phase=='escape' and automatic and self.gather_enabled and
                plan.leader_verified and not formation_clear and danger.any() and
                (distance<minimum or not self.arrival_clear(np.asarray([target]),plan,view,clearance)[0])):
            continued=self.continue_escape(image,plan,view,danger,target,
                'Extending the current retreat beyond its stopping reserve; verifying follower clearance after movement.',clearance=clearance)
            if continued is not None:return continued
        if distance<45 and self.phase=='escape' and plan.leader_verified and not formation_clear and danger.any():
            # Reaching the leader's waypoint may leave a slow follower inside
            # the remembered warning. Use the existing formation/route planner
            # for a farther verified target; do not invent a larger hazard.
            continued=self.continue_escape(image,plan,view,danger,target,
                'Continuing beyond the leader waypoint; verifying follower clearance after movement.',clearance=clearance)
            if continued is None:
                return DodgePlan('blocked',danger,plan.anchor,
                    reason='Leader reached the retreat point; followers still need a verified escape route.',
                    party=plan.party,screen_to_map=view.screen_to_map)
            return continued
        if distance<45 and self.phase=='fight':
            if self.arrived_at is None:self.arrived_at=now
            # Keep clicking briefly after the leader arrives so followers can gather.
            if now-self.arrived_at>1.2:return plan if confirmed else DodgePlan('clear',danger,plan.anchor,reason='Positioning attempt complete; party clearance unverified.',party=plan.party,screen_to_map=view.screen_to_map)
        # A blocked leader/camera must not create endless positioning clicks.
        # A camera outage must not spend the entire positioning budget after
        # one short drag. Bound actual steering time, while requiring a newly
        # verified map/route for every additional input.
        exhausted=(self.fight_input_seconds>=6 if self.gather_enabled else now-self.phase_at>6)
        if self.phase=='fight' and exhausted and not confirmed:return plan
        recorded=self.profile.get('route') if self.profile and self.phase=='escape' and not self.escape_fallback else None
        result=waypoint(image,plan,view,self.navigator,goal,self.panel,danger,recorded,joystick=self.gather_enabled)
        if result is None:
            if self.phase=='escape' and plan.state=='candidate' and plan.destination is not None:
                self.escape_fallback=True
                self.auto_goal=view.screen_to_map@np.array([*plan.destination,1.])
                plan.reason='Preferred retreat is not visible; using the verified automatic escape. '+plan.reason
                return plan
            if self.phase=='escape' and self.auto_goal is not None:
                fallback=waypoint(image,plan,view,self.navigator,self.auto_goal,self.panel,danger,joystick=self.gather_enabled)
                if fallback is not None:
                    point,clickable=fallback
                    return DodgePlan('candidate',danger,plan.anchor,point,
                        'Continuing the automatic escape through the warning flash; rechecking ground.',
                        plan.party,False,view.walkable,clickable,view.screen_to_map,
                        leader_verified=plan.leader_verified)
            if self.profile:
                return DodgePlan('blocked',danger,plan.anchor,reason=f'No visible ground click toward the {self.phase} position yet; route may be offscreen or covered.',party=plan.party,screen_to_map=view.screen_to_map)
            return plan
        point,clickable=result
        return DodgePlan('candidate',danger,plan.anchor,point,
            f'Moving toward {self.profile.get("source","saved") if self.profile else "previous"} {self.phase} position; gathering followers, clearance unverified.',
            plan.party,False,view.walkable,clickable,view.screen_to_map,purpose=self.phase,
            leader_verified=plan.leader_verified)


class GoTrail:
    """Learn a retreat from observed camera travel, not from screen coordinates."""
    def __init__(self):self.samples=[];self.scale=1.

    def moving(self,now):
        """Recent mapped travel means Go is working, even before a boss HUD."""
        recent=[p for t,p in self.samples if 0<=now-t<=3.]
        return bool(len(recent)>=2 and now-self.samples[-1][0]<=1. and
                    any(math.dist(p,recent[-1])>=60*self.scale for p in recent[:-1]))

    def observe(self,view,anchor,now):
        point=view.screen_to_map@np.array([*anchor,1.])
        self.scale=float(np.linalg.norm(view.screen_to_map[:,0]))
        if self.samples:
            last_time,last=self.samples[-1]
            if now-last_time<.15:return
            if now-last_time>2 or math.dist(point,last)>500*self.scale:
                self.samples=[]  # No inferred route across a gap/teleport.
        self.samples.append((now,point))
        self.samples=self.samples[-160:]

    def positions(self):
        if len(self.samples)<3:return None
        final=self.samples[-1][1]
        moved=[i for i,(_,p) in enumerate(self.samples) if math.dist(p,final)>25*self.scale]
        if not moved:return None
        arrived=min(moved[-1]+1,len(self.samples)-1)
        arrival_time=self.samples[arrived][0]
        if arrival_time-self.samples[0][0]<1:return None
        target_time=arrival_time-3
        eligible=[(t,p) for t,p in self.samples[:arrived+1] if t<=target_time]
        _,target=eligible[-1] if eligible else self.samples[0]
        if math.dist(final,target)<80*self.scale:return None
        return dict(fight=final.tolist(),escape=target.tolist(),enabled=True,source='Go-route',
                    route=[p.tolist() for _,p in self.samples[:arrived+1]])
