"""Short, bounded movement through the visible joystick, not actor hit boxes."""
from functools import lru_cache
import math

import cv2
import numpy as np


@lru_cache(maxsize=1)
def ring_samples():
    angles = np.arange(0, 360, 2)*np.pi/180
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    radii = np.r_[np.arange(23, 34), np.arange(50, 63)]
    offsets = np.array([(x, y) for y in (-4, 0, 4) for x in (-4, 0, 4)])
    return directions, radii, offsets


@lru_cache(maxsize=4)
def nominal_samples(size):
    """Cache sampling geometry only; both visible rings are rechecked each time."""
    width,height=size
    unit,radii,offsets=ring_samples()
    nominal=np.array([width*.5,height*.697])
    centers=offsets+nominal
    origin=np.rint(nominal-105).astype(int)
    samples=centers[:,None,None,:]+radii[None,:,None,None]*unit[None,None,:,:]
    inside=np.rint(samples-2*unit).astype(int)-origin
    outside=np.rint(samples+2*unit).astype(int)-origin
    return centers,origin,inside,outside


def joystick_center(image):
    """Require the base ring and knob near the known normalized layout.

    Position alone is insufficient: a covered, absent or displaced joystick
    cannot authorize a gesture. The dungeon screen is verified by the caller.
    """
    if image.width != 780 or not 1350 <= image.height <= 1420:
        return None
    unit, radii, offsets = ring_samples()
    centers,origin,inside,outside=nominal_samples(image.size)
    left,top=origin
    crop=cv2.cvtColor(np.asarray(image.crop((left,top,left+210,top+210)).convert('RGB')),cv2.COLOR_RGB2GRAY)
    contrast = np.abs(crop[outside[..., 1], outside[..., 0]].astype(np.int16) -
                      crop[inside[..., 1], inside[..., 0]])
    support = (contrast > 12).mean(axis=2)
    inner, outer = support[:, :11].max(axis=1), support[:, 11:].max(axis=1)
    valid = (inner >= .85) & (outer >= .70)
    if not valid.any():
        gray=cv2.cvtColor(np.asarray(image.convert('RGB')),cv2.COLOR_RGB2GRAY)
        # The knob moves inside the fixed base while a drag is active, including
        # frames still arriving just after our preceding command releases it.
        # Propose its displaced circle, then apply the same arc-support test.
        # An outer ring alone, or a displaced entire control, remains insufficient.
        nominal=np.array([image.width*.5,image.height*.697])
        left,top=np.rint(nominal-105).astype(int)
        crop=gray[top:top+210,left:left+210]
        if (outer>=.70).any():base=centers[np.argmax(outer)]
        else:
            # A touch can relocate this floating base slightly as well. Require
            # the full large ring within 24px of the established control area.
            bases=cv2.HoughCircles(crop,cv2.HOUGH_GRADIENT,1,12,param1=90,param2=25,minRadius=50,maxRadius=64)
            if bases is None:return None
            bases=bases[0,:,:2]+[left,top]
            bases=bases[np.linalg.norm(bases-nominal,axis=1)<=24]
            if not len(bases):return None
            samples=bases[:,None,None,:]+radii[None,11:,None,None]*unit[None,None,:,:]
            inside=np.rint(samples-2*unit).astype(int);outside=np.rint(samples+2*unit).astype(int)
            contrast=np.abs(gray[outside[...,1],outside[...,0]].astype(np.int16)-gray[inside[...,1],inside[...,0]])
            coverage=(contrast>12).mean(axis=2).max(axis=1)
            if coverage.max()<.70:return None
            base=bases[coverage.argmax()]
        circles=cv2.HoughCircles(crop,cv2.HOUGH_GRADIENT,1,12,param1=90,param2=25,minRadius=23,maxRadius=34)
        if circles is None:return None
        knobs=circles[0,:,:2]+[left,top]
        knobs=knobs[np.linalg.norm(knobs-base,axis=1)<=65]
        if not len(knobs):return None
        samples=knobs[:,None,None,:]+radii[None,:11,None,None]*unit[None,None,:,:]
        inside=np.rint(samples-2*unit).astype(int);outside=np.rint(samples+2*unit).astype(int)
        contrast=np.abs(gray[outside[...,1],outside[...,0]].astype(np.int16)-gray[inside[...,1],inside[...,0]])
        if (contrast>12).mean(axis=2).max()<.85:return None
        return tuple(np.rint(base).astype(int))
    score = np.where(valid, np.minimum(inner, outer), -1)
    return tuple(np.rint(centers[score.argmax()]).astype(int))


def escape_gesture(image, plan, held_origin=None):
    """Bound steering to the verified straight route; travel can hold longer."""
    if plan.state != 'candidate' or plan.destination is None or plan.mapped_ground is None:
        return None
    # A delivered down establishes the floating base until that exact contact
    # is released. Its knob/rim can be covered by a floor warning during a hold.
    # Re-recognition is required to START contact, not to continue that contact.
    center = held_origin if held_origin is not None else joystick_center(image)
    if center is not None and (len(center)!=2 or not np.isfinite(center).all() or
            not .38*image.width<=center[0]<=.62*image.width or
            not .63*image.height<=center[1]<=.76*image.height):return None
    if center is None:
        return None
    gathering=plan.purpose=='gather'
    if gathering:
        if not plan.leader_verified or plan.gather_direction is None:return None
        vector=np.asarray(plan.gather_direction,dtype=float)
        if not np.isfinite(vector).all() or not .99<=np.linalg.norm(vector)<=1.01:return None
        x,y=plan.anchor;h,w=plan.mapped_ground.shape
        if not (0<=x<w and 0<=y<h) or not plan.mapped_ground[y,x] or plan.danger[y,x]:return None
        if cv2.distanceTransform((plan.danger==0).astype(np.uint8),cv2.DIST_L2,5)[y,x]<45:return None
        ray=np.rint(np.array([x,y])+np.arange(1,101)[:,None]*vector).astype(int)
        inside=(ray[:,0]>=0)&(ray[:,0]<w)&(ray[:,1]>=0)&(ray[:,1]<h)
        outside=np.flatnonzero(~inside)
        if len(outside):ray=ray[:outside[0]]
        if not len(ray):return None
        blocked=np.flatnonzero(plan.mapped_ground[ray[:,1],ray[:,0]]==0)
        if not len(blocked) or plan.danger[ray[:blocked[0],1],ray[:blocked[0],0]].any():return None
        ys,xs=np.where(plan.danger>0)
        if not len(xs) or np.dot(np.array([x-xs.mean(),y-ys.mean()]),vector)<=0:return None
        vector=vector*70
    else:vector = np.array(plan.destination, float)-plan.anchor
    distance = float(np.linalg.norm(vector))
    if distance < 35:
        return None
    # A joystick is directional, so it must not substitute for a route requiring
    # pathfinding around a wall. Check the full segment again on this fresh map.
    line = np.rint(np.linspace(plan.anchor, plan.destination, math.ceil(distance)+1)).astype(int)
    h, w = plan.mapped_ground.shape
    if not gathering and ((line < 0).any() or (line[:, 0] >= w).any() or (line[:, 1] >= h).any() or
            not plan.mapped_ground[line[:, 1], line[:, 0]].all()):
        return None
    end = np.rint(np.array(center)+vector/distance*70).astype(int)
    # The entire gesture stays in the joystick's central area, away from Auto,
    # ALTS AUTO, skills, chest, and DG Goal; it never drags on the destination.
    if not (.38*w <= end[0] <= .62*w and .63*h <= end[1] <= .76*h):
        return None
    # A verified edge permits a renewable directional gather while followers
    # catch up. Dispatch also clips to the original absolute gather deadline.
    duration = 650 if gathering else 300 if distance >= 100 else 150
    if plan.purpose=='escape' and plan.screen_to_map is not None:
        # Continue a long verified retreat through the usual retry interval.
        # Short routes receive a smaller contact budget. The 480 world-pixels/s
        # estimate is not a measured player-speed ceiling; an in-progress game
        # movement step may also finish after release. Recheck actual progress.
        scale=float(np.linalg.norm(plan.screen_to_map[:,0]))
        if not math.isfinite(scale) or scale<=0:return None
        duration=max(100,min(650,int(max(0,distance-45)*scale/480*1000)))
    if plan.purpose=='preclear':
        if plan.screen_to_map is None:return None
        # Longer travel holds reduce stop/start combat between gestures. Use
        # the same 480 world-pixels/s planning estimate and a 45px waypoint
        # margin, with a 650ms contact cap. This cannot guarantee an endpoint.
        scale=float(np.linalg.norm(plan.screen_to_map[:,0]))
        duration=max(100,min(650,int(max(0,distance-45)*scale/480*1000)))
    return (*center, int(end[0]), int(end[1]), duration)
