"""Refresh an already confirmed escape against newer, registered camera pixels."""
from dataclasses import dataclass, replace
import cv2
import numpy as np
from .avoidance import world_mask, warning_observation_mask, party_positions, mapped_destination
from .warning_scan import SceneryReference


def refresh_travel_view(image,view,captured,fresh,fresh_at,panel,*,validated_view=None):
    """Use newer camera pixels after slow absolute travel/map discovery.

    The old image is only a registration reference, never an input frame.
    Current coordinates and the route still need checking by the caller.
    """
    if (view is None or view.background is None or image.size!=fresh.size or
            not 0<fresh_at-captured<=1.5):return None
    current=validated_view(fresh,fresh_at,panel) if validated_view is not None else None
    if current is not None:return current
    reference=SceneryReference(image,view,captured,panel,reuse_points=True)
    # Absolute registration may finish during seed construction. It belongs
    # to these exact fresh pixels, even when the old seed cannot track them.
    current=validated_view(fresh,fresh_at,panel) if validated_view is not None else None
    if current is not None:return current
    if not reference.usable():return None
    current=reference.align(fresh,fresh_at,panel)
    # The exact accepted pose can arrive while optical flow is failing too.
    if current is None and validated_view is not None:
        current=validated_view(fresh,fresh_at,panel)
    return current


def refresh_warning_view(image,view,mask,captured,fresh,fresh_at,panel,*,validated_view=None):
    """Carry confirmed map-space warning evidence onto a matched newer scene."""
    if (view is None or view.background is None or mask is None or not mask.any() or
            mask.shape!=(image.height,image.width) or image.size!=fresh.size or
            not 0<fresh_at-captured<=.5):return None
    current=refresh_travel_view(image,view,captured,fresh,fresh_at,panel,validated_view=validated_view)
    if current is None:return None
    transform=cv2.invertAffineTransform(current.screen_to_map)@np.vstack((view.screen_to_map,[0,0,1]))
    projected=cv2.warpAffine(mask,transform,fresh.size,flags=cv2.INTER_NEAREST)
    if not projected.any():return None
    return current,projected


class RetreatScenery:
    """Bridge a scanner outage using freshly matched adjacent retreat frames."""
    def __init__(self):self.frame=None;self.origin=None;self.matrix=None

    def observe(self,image,view,captured,panel,retreating):
        if view is not None:
            self.frame=(image,view,captured);self.origin=captured
            self.matrix=view.screen_to_map.copy()
            return view
        if not retreating or self.frame is None or self.origin is None:return None
        old,previous,at=self.frame
        if not 0<captured-at<=.5 or captured-self.origin>2 or image.size!=old.size:return None
        reference=SceneryReference(old,previous,at,panel,reuse_points=True)
        if not reference.usable(12):return None
        current=reference.align(image,captured,panel)
        if current is None:return None
        relative=current.screen_to_map[:,:2]@np.linalg.inv(self.matrix[:,:2])
        scale=float(np.linalg.norm(relative[:,0]))
        angle=float(np.degrees(np.arctan2(relative[1,0],relative[0,0])))
        if not .985<=scale<=1.015 or abs(angle)>.3:return None
        self.frame=(image,current,captured)
        return current


class TravelScenery(RetreatScenery):
    """Track adjacent travel frames; periodically renew against the map asset."""
    def locate(self,image,navigator,captured,panel):
        current=self.observe(image,None,captured,panel,True)
        if current is not None:
            navigator.follow_registered(image,current)
            return current
        return self.observe(image,navigator.locate(image,panel),captured,panel,False)

    def refreshed(self,image,view,captured):
        # Registration after slow discovery moves the frame forward, but does
        # not renew the absolute map match's two-second lifetime.
        if self.origin is not None and 0<=captured-self.origin<=2:
            self.frame=(image,view,captured)


@dataclass(frozen=True)
class EscapeReference:
    """One refresh's old-frame preparation, never a renewed map observation."""
    image: object
    view: object
    captured: float
    panel: tuple | None
    size: tuple
    reference: SceneryReference

    def matches(self,image,view,captured,panel):
        key=tuple(panel) if panel is not None else None
        return (self.image is image and self.view is view and self.captured==captured
                and self.panel==key and self.size==image.size)


def prepare_escape_reference(image,view,captured,panel):
    if view is None or view.background is None:return None
    key=tuple(panel) if panel is not None else None
    return EscapeReference(image,view,captured,key,image.size,
                           SceneryReference(image,view,captured,panel,reuse_points=True))


def refresh_escape(image,plan,view,captured,fresh,fresh_at,panel,leader,anchor_fraction,diagnostic=None,evidence=None,*,party_radius=140,validated_view=None,prepared_reference=None):
    def blocked(reason):
        if diagnostic is not None:diagnostic['steering_refresh_blocked']=reason
        return None
    # Only carry an existing, confirmed world-space retreat across a short
    # camera step. This path cannot detect a new warning or renew map tracking.
    if (plan.state!='candidate' or plan.purpose not in ('escape','gather') or
            plan.destination is None or view is None or view.background is None or
            plan.screen_to_map is None or image.size!=fresh.size or
            not 0<fresh_at-captured<=.5):return blocked('not a recent registered escape')
    current=validated_view(fresh,fresh_at,panel) if validated_view is not None else None
    if current is None:
        reference=(prepared_reference.reference if isinstance(prepared_reference,EscapeReference)
            and prepared_reference.matches(image,view,captured,panel) else
            SceneryReference(image,view,captured,panel,reuse_points=True))
        current=validated_view(fresh,fresh_at,panel) if validated_view is not None else None
        if current is None:
            if not reference.usable(12):return blocked('insufficient scenery points')
            current=reference.align(fresh,fresh_at,panel)
            if current is None and validated_view is not None:
                current=validated_view(fresh,fresh_at,panel)
            if current is None:return blocked('camera registration: '+str(reference.failure))
    transform=cv2.invertAffineTransform(current.screen_to_map)@np.vstack((plan.screen_to_map,[0,0,1]))
    danger=cv2.warpAffine(plan.danger,transform,fresh.size,flags=cv2.INTER_NEAREST)
    # Include any newly confirmed expansion seen by the independent scanner.
    # This refresh must never shrink the earlier danger or clear its memory.
    if evidence is not None:
        observed,_=evidence(current,fresh_at,fresh.size)
        if observed is not None and observed.any():
            expanded=(cv2.distanceTransform((observed==0).astype(np.uint8),cv2.DIST_L2,5)<=90)
            danger=cv2.bitwise_or(danger,expanded.astype(np.uint8)*255)
    # Hazards may lie beneath the HUD, but the destination must never be there.
    target=np.rint(transform@np.array([*plan.destination,1])).astype(int)
    x,y=target;w,h=fresh.size
    allowed=world_mask(fresh.size,panel)
    if not (12<=x<w-12 and 12<=y<h-12) or not allowed[y,x] or danger[y,x]:return blocked('destination covered or in danger')
    if not current.walkable[y-11:y+12,x-11:x+12].all():return blocked('destination not walkable')
    anchor=leader.locate(fresh,current,fresh_at)
    verified=anchor is not None
    if anchor is None:
        # A verified leader cannot silently become a guessed position mid-drag.
        if plan.leader_verified:return blocked('leader coordinates unverified')
        anchor=tuple(round(v*s) for v,s in zip(anchor_fraction,fresh.size))
    party=party_positions(fresh,warning_observation_mask(fresh.size,panel),anchor,max_distance=520)
    whole_party_clear=False
    reason=plan.reason
    if plan.automatic_target and plan.purpose=='escape':
        # The camera, leader, visible followers and confirmed hazard may all
        # have changed since this target was selected. Recheck that same target
        # through the original formation/progress rules; do not select another
        # direction here. Its terrain square was checked above, and the full
        # straight route is still checked independently before dispatch.
        clearance=cv2.distanceTransform((danger==0).astype(np.uint8),cv2.DIST_L2,5)
        safe=(allowed>0)&(clearance>=32)
        routes=(target.reshape(1,2),np.array([np.linalg.norm(target-anchor)]))
        accepted,whole_party_clear=mapped_destination(safe,clearance,anchor,party,
            party_radius,target,routes)
        if accepted is None:return blocked('destination no longer clears or advances the formation')
        reason=('Projected party clearance; verifying after movement.' if whole_party_clear
                else 'Moving farther out; followers still need rechecking.')
    # The usual escape_gesture and DodgeController independently verify the
    # complete route, current control, and endpoint immediately before input.
    direction=plan.gather_direction
    if direction is not None:
        direction=transform[:,:2]@direction
        direction=tuple(direction/np.linalg.norm(direction))
    result=replace(plan,anchor=anchor,destination=tuple(map(int,target)),danger=danger,
                   party=party,whole_party_clear=whole_party_clear,reason=reason,
                   mapped_ground=current.walkable,screen_to_map=current.screen_to_map,
                   clickable_ground=None,leader_verified=verified,gather_direction=direction)
    return result,current
