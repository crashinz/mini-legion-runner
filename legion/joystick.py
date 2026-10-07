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


def joystick_center(image):
    """Require both concentric control rings near the known normalized layout.

    Position alone is insufficient: a covered, absent or displaced joystick
    cannot authorize a gesture. The dungeon screen is verified by the caller.
    """
    if image.width != 780 or not 1350 <= image.height <= 1420:
        return None
    gray = cv2.cvtColor(np.asarray(image.convert('RGB')), cv2.COLOR_RGB2GRAY)
    unit, radii, offsets = ring_samples()
    centers = offsets + np.array([image.width*.5, image.height*.697])
    samples = centers[:, None, None, :] + radii[None, :, None, None]*unit[None, None, :, :]
    inside = np.rint(samples-2*unit).astype(int)
    outside = np.rint(samples+2*unit).astype(int)
    contrast = np.abs(gray[outside[..., 1], outside[..., 0]].astype(np.int16) -
                      gray[inside[..., 1], inside[..., 0]])
    support = (contrast > 12).mean(axis=2)
    inner, outer = support[:, :11].max(axis=1), support[:, 11:].max(axis=1)
    valid = (inner >= .85) & (outer >= .70)
    if not valid.any():
        return None
    score = np.where(valid, np.minimum(inner, outer), -1)
    return tuple(np.rint(centers[score.argmax()]).astype(int))


def escape_gesture(image, plan):
    """Translate a verified straight map route into at most 300 ms of steering."""
    if plan.state != 'candidate' or plan.destination is None or plan.mapped_ground is None:
        return None
    center = joystick_center(image)
    if center is None:
        return None
    vector = np.array(plan.destination, float)-plan.anchor
    distance = float(np.linalg.norm(vector))
    if distance < 35:
        return None
    # A joystick is directional, so it must not substitute for a route requiring
    # pathfinding around a wall. Check the full segment again on this fresh map.
    line = np.rint(np.linspace(plan.anchor, plan.destination, math.ceil(distance)+1)).astype(int)
    h, w = plan.mapped_ground.shape
    if ((line < 0).any() or (line[:, 0] >= w).any() or (line[:, 1] >= h).any() or
            not plan.mapped_ground[line[:, 1], line[:, 0]].all()):
        return None
    end = np.rint(np.array(center)+vector/distance*70).astype(int)
    # The entire gesture stays in the joystick's central area, away from Auto,
    # ALTS AUTO, skills, chest, and DG Goal; it never drags on the destination.
    if not (.38*w <= end[0] <= .62*w and .63*h <= end[1] <= .76*h):
        return None
    duration = 300 if distance >= 100 else 150
    return (*center, int(end[0]), int(end[1]), duration)
