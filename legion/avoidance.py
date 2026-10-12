"""Visual warning detection and conservative ground-target planning.

This module never sends input. The runner controls when a fresh plan may be used.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import cv2
import numpy as np
import numexpr as ne
from PIL import Image, ImageDraw

# Other workers already run concurrently. One compiled pass avoids a long
# chain of temporary NumPy arrays and repeated Python-thread handoffs.
ne.set_num_threads(1)


@dataclass
class DodgePlan:
    state: str
    danger: np.ndarray
    anchor: tuple[int, int]
    destination: tuple[int, int] | None = None
    reason: str = ''
    party: tuple[tuple[int,int], ...] = ()
    whole_party_clear: bool = False
    mapped_ground: np.ndarray | None = None
    clickable_ground: np.ndarray | None = None
    screen_to_map: np.ndarray | None = None
    purpose: str = 'escape'
    leader_verified: bool = False
    gather_direction: tuple[float,float] | None = None
    # Automatic targets require formation clearance/progress. Route waypoints
    # and edge-gathering have separate admission rules, even during escape.
    automatic_target: bool = False
    # Stationary retreat parking requires observed current formation clearance;
    # whole_party_clear above describes the projected destination instead.
    current_formation_clear: bool = False
    # Absolute source/episode bound for an edge-gather contact, unchanged by
    # camera refresh. Dispatch must not renew beyond this original deadline.
    gather_until: float | None = None


def world_mask(size, panel):
    width,height=size
    mask=np.zeros((height,width),np.uint8)
    # Exclude HUD, chat, skills, minimap, reward chest, DG Goal, and Auto buttons.
    mask[round(height*.27):round(height*.76),round(width*.16):round(width*.79)]=255
    if panel is not None:
        left,top,right,bottom=[round(v*(width if i%2==0 else height)) for i,v in enumerate(panel)]
        mask[max(0,top-46):min(height,bottom+12),:min(width,right+10)]=0
    mask[:round(height*.43),round(width*.68):]=0
    mask[round(height*.56):,round(width*.77):]=0
    return mask


def warning_observation_mask(size,panel):
    """Observe exposed battlefield beside controls; never expand input targets."""
    allowed=world_mask(size,panel)
    w,h=size
    allowed[round(h*.30):round(h*.44),round(w*.025):round(w*.16)]=255
    # The tank can fight at the screen edge while the ranged leader remains
    # near the centre. Preserve that ground and its floating health bars.
    # Leave the actual Auto controls and their captions excluded.
    allowed[round(h*.48):round(h*.76),round(w*.77):]=255
    allowed[round(h*.58):round(h*.66),round(w*.77):round(w*.95)]=0
    allowed[round(h*.67):round(h*.74),round(w*.77):round(w*.95)]=0
    # The inventory shortcut occupies the low right corner.
    allowed[round(h*.735):,round(w*.91):]=0
    if panel is not None:
        left,top,right,bottom=[round(v*(w if i%2==0 else h)) for i,v in enumerate(panel)]
        allowed[max(0,top-46):min(h,bottom+12),:min(w,right+10)]=0
    return allowed


def warning_pixels(image):
    rgb=np.asarray(image.convert('RGB'),dtype=np.int16)
    red,green,blue=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
    # Pink-red translucent fill, excluding orange torches/brown rock and white flashes.
    return ((red-green>18)&(blue-green>4)&(red-blue>10)&(red>100)&(red<240)).astype(np.uint8)*255


def colour_distance(first,second):
    """Maximum channel error without a strided NumPy reduction per pixel."""
    r,g,b=cv2.split(cv2.absdiff(first,second))
    return cv2.max(cv2.max(r,g),b)


def warm_floor_warning(current,normal,*,faint=False):
    """A green-darkening red overlay on verified yellow floor.

    Dim Mine's deck has very little blue to begin with. Requiring pink pixels
    loses its warning. Preserve red/blue relative to that exact floor while
    requiring substantial green loss; shadows and bright gold effects fail.
    Geometry and independent temporal confirmation still apply to this mask.
    """
    r,g,b=current.transpose(2,0,1);br,bg,bb=normal.transpose(2,0,1)
    chroma=.10 if faint else .18
    red_floor=.95 if faint else .92
    return ne.evaluate('(bg>95)&(br-bg>25)&(bg>bb*2)&(r>br*red_floor)&(r<br*1.13)&'
                       '(g<bg*.88)&(b>=bb*.40)&(b<=bb*1.3+8)&'
                       '(b/where(bb>20,bb,20)-g/where(bg>1,bg,1)>chroma)')


class RingPreparation:
    """One quick scan's pixel work, shared only with its same-frame wide job.

    Inputs are immutable worker-owned frame arrays. Identity, scale and the
    exact analysis crop bind this holder; it never contains temporal evidence,
    seeds, accepted shapes or a source clock. The quick producer completes it
    before the single floor worker receives it, so consumers never wait.
    """
    def __init__(self,image,allowed,background,walkable,scale):
        self.inputs=(image,allowed,background,walkable)
        self.size=image.size
        self.scale=scale
        self.box=analysis_box(allowed)
        self.pixels=None

    def matches(self,image,allowed,background,walkable,scale,box):
        return (all(old is new for old,new in zip(self.inputs,(image,allowed,background,walkable)))
                and self.size==image.size and self.scale==scale and self.box==box)


@dataclass(frozen=True)
class RingPixels:
    rgb: np.ndarray
    glow: np.ndarray
    mask: np.ndarray
    agreement: np.ndarray
    gr: np.ndarray
    bl: np.ndarray
    brown: np.ndarray
    deck: np.ndarray
    circles: tuple
    extra: tuple

    def immutable(self):
        # Bytes-backed arrays cannot be made writable by either consumer.
        def owned(array):
            return np.frombuffer(array.tobytes(),dtype=array.dtype).reshape(array.shape)
        return RingPixels(*(owned(getattr(self,name)) for name in
            ('rgb','glow','mask','agreement','gr','bl','brown','deck')),self.circles,self.extra)


def warning_regions(image, allowed, background=None, walkable=None,early=False,rings=None,scale=1.,ring_seeds=(),partials=None,ring_only=False,ring_clear_before=None,ring_onsets=None,ring_anchor=None,ring_search=True,ring_arcs=None,ring_recovery_before=None,ring_strong_onsets=None,ring_preparation=None,_ring_preparation=None):
    box=analysis_box(allowed)
    if ring_preparation is not None:
        _ring_preparation=(ring_preparation if ring_only and
            ring_preparation.matches(image,allowed,background,walkable,scale,box) else None)
    if box is not None:
        x,y,right,bottom=box;sl=np.s_[y:bottom,x:right]
        result=np.zeros_like(allowed)
        local_rings=[] if rings is not None else None
        local_partials=[] if partials is not None else None
        local_onsets=[] if ring_onsets is not None else None
        local_strong=[] if ring_strong_onsets is not None else None
        local_arcs=[] if ring_arcs is not None else None
        result[sl]=warning_regions(image.crop(box),allowed[sl],
            background[sl] if background is not None else None,
            walkable[sl] if walkable is not None else None,early,local_rings,scale,
            [(cx-x,cy-y,r) for cx,cy,r in ring_seeds],local_partials,ring_only,
            ring_clear_before[sl] if ring_clear_before is not None else None,local_onsets,
            (ring_anchor[0]-x,ring_anchor[1]-y) if ring_anchor is not None else None,ring_search,local_arcs,ring_recovery_before[sl] if ring_recovery_before is not None else None,local_strong,
            _ring_preparation=_ring_preparation)
        if rings is not None:rings.extend((cx+x,cy+y,r,support,run) for cx,cy,r,support,run in local_rings)
        if local_onsets is not None:ring_onsets.extend((cx+x,cy+y,r) for cx,cy,r in local_onsets)
        if local_strong is not None:ring_strong_onsets.extend((cx+x,cy+y,r) for cx,cy,r in local_strong)
        if local_arcs is not None:ring_arcs.extend((cx+x,cy+y,r,arc) for cx,cy,r,arc in local_arcs)
        if local_partials:
            fragment=np.zeros_like(allowed);fragment[sl]=local_partials[0];partials.append(fragment)
        return result
    if background is not None:
        # The same red overlay is pink on stone and orange-red on yellow earth.
        # Compare against the registered map so existing warm scenery is not danger.
        pixels=_ring_preparation.pixels if _ring_preparation is not None else None
        rgb=pixels.rgb if pixels is not None else np.asarray(image.convert('RGB'),dtype=np.float32)
        # White/yellow spell cores bleed red into adjacent floor pixels. The
        # warning tint darkens green; brightening it is evidence of spell glow.
        if pixels is not None:glow=pixels.glow
        else:
            r,g=rgb[:,:,0],rgb[:,:,1];bg=background[:,:,1]
            hot=ne.evaluate('(r>235)&(g>180)&(g-bg>25)')
            glow=cv2.dilate(hot.astype(np.uint8),np.ones((round(25*scale)|1,)*2,np.uint8))>0
        if ring_only:
            if rings is not None and walkable is not None:
                rings.extend(warning_rings(rgb,background,allowed,walkable,glow,scale,ring_seeds,ring_clear_before,ring_onsets,ring_anchor,ring_search,ring_arcs,ring_recovery_before,ring_strong_onsets,_preparation=_ring_preparation))
            return np.zeros_like(allowed)
        # The boss's permanent oval can cover more than the filled-warning
        # minimum area when it moves into exposed floor. Exclude the same
        # compact target-marker pixels from fill/fragment detection as rings.
        marker=target_marker_pixels(rgb,scale)
        filtered=rgb.copy();filtered[glow|marker]=background[glow|marker]
        current=cv2.GaussianBlur(filtered,(5,5),0)
        normal=cv2.GaussianBlur(background.astype(np.float32),(5,5),0)
        r,g,b=current[:,:,0],current[:,:,1],current[:,:,2]
        br,bg,bb=normal[:,:,0],normal[:,:,1],normal[:,:,2]
        # A translucent red warning does not remove disproportionately more blue
        # than green on grey floor. Orange smoke darkens a large patch for several
        # frames while removing extra blue. Broad fills need this colour evidence
        # as well as temporal persistence; repeated orange smoke is not danger.
        blue_retained=b/np.maximum(bb,1)-g/np.maximum(bg,1)>-.06
        changed=((r-g>25)&((r-g)-(br-bg)>25)&(g<bg*.94)&(b>g*.4)&
                 (b<bb*1.2+8)&(r>br*.72)&(r>110)&blue_retained)
        changed|=warm_floor_warning(current,normal)
        if walkable is not None: changed&=walkable>0
        # A registered scene needs evidence of changed floor colour. Unqualified
        # pink character/spell pixels must not bypass that check.
        # Small red spell/body patches can persist for two frames. Filled-area
        # confirmation needs a broad footprint; smaller exposed floor belongs
        # to the separate three-observation fragment path below.
        result=filled_regions(changed.astype(np.uint8)*255,allowed,allow_clipped=True,min_area=6000,scale=scale)
        if early:
            if partials is not None:
                partials.append(partial_floor_regions(rgb,background,allowed,walkable,scale))
            # Faint fill over yellow earth keeps most of the original red channel.
            # Ordinary dark shadows lose red as well and fail this additional test.
            faint=((r-g>20)&((r-g)-(br-bg)>15)&(g<bg*.97)&(b>g*.4)&
                   (b<bb*1.2+8)&(r>br*.90)&(r>110)&blue_retained)
            if walkable is not None:faint&=walkable>0
            result=cv2.bitwise_or(result,filled_regions(faint.astype(np.uint8)*255,allowed,allow_clipped=True,min_area=6000,scale=scale))
            # Early partial fill retains the floor's green/blue proportions under
            # a red tint. Orange skin and fire change those proportions instead.
            tint_consistent=np.abs(g/np.maximum(bg,1)-b/np.maximum(bb,1))<.15
            fragments=filled_regions((faint&tint_consistent).astype(np.uint8)*255,allowed,
                                     allow_clipped=True,min_area=1400,min_width=45,fragments=True,scale=scale)
            if partials is not None:
                partials[0]=cv2.bitwise_or(partials[0],fragments)
            else:
                result=cv2.bitwise_or(result,fragments)
            result=cv2.bitwise_or(result,warning_outlines(Image.fromarray(filtered.astype(np.uint8)),allowed,background,scale))
            if rings is not None and walkable is not None:
                rings.extend(warning_rings(rgb,background,allowed,walkable,glow,scale,ring_seeds))
        return result
    original=filled_regions(warning_pixels(image),allowed)
    if early:original=cv2.bitwise_or(original,warning_outlines(image,allowed))
    return original


def partial_floor_regions(rgb,background,allowed,walkable,scale=1.):
    """Keep thick, map-relative red fragments obscured by actors or bright spells.

    Warning textures also darken red and add blue. A ratio-only tint test loses
    those fragments. Fit a translucent dark-red layer instead; gold/white spell
    glow and unchanged red scenery do not fit this colour transformation.
    Temporal confirmation still belongs to the scanner.
    """
    current=cv2.GaussianBlur(rgb.astype(np.float32,copy=False),(3,3),0)
    background=background.astype(np.float32,copy=False)
    normal=cv2.GaussianBlur(background,(3,3),0)
    r,g,b=current.transpose(2,0,1);br,bg,bb=normal.transpose(2,0,1)
    rr,rg,rb=210-br,20-bg,45-bb
    dr,dg,db=r-br,g-bg,b-bb
    alpha=(dr*rr+dg*rg+db*rb)/np.maximum(rr*rr+rg*rg+rb*rb,1)
    error=cv2.max(cv2.max(np.abs(dr-alpha*rr),np.abs(dg-alpha*rg)),np.abs(db-alpha*rb))
    pixels=((alpha>.10)&(alpha<.85)&(error<22)&(g<bg*.94)&
            (b>g*.5)&(b<bb*1.2+8)&(r>br*.72)&(r>110)&
            ((r-g)-(br-bg)>20))
    # A faint flash on yellow boards preserves red before green darkens fully.
    # Keep this weaker tint in the separately verified fragment path only.
    pixels|=warm_floor_warning(current,normal,faint=True)
    hot=(rgb[:,:,0]>235)&(rgb[:,:,1]>180)&(rgb[:,:,1]-background[:,:,1]>25)
    glow=cv2.dilate(hot.astype(np.uint8),np.ones((round(9*scale)|1,)*2,np.uint8))
    pixels&=glow==0
    pixels&=~target_marker_pixels(rgb,scale)
    if walkable is not None:pixels&=walkable>0
    return filled_regions(pixels.astype(np.uint8)*255,allowed,allow_clipped=True,
                          min_area=1200,min_width=30,fragments=True,scale=scale,opening=3)


def hidden_warning_extent(raw,allowed,panel):
    """Bound uncertainty behind DG Goal without making it a clickable surface.

    A confirmed fragment touching the panel cannot establish that the hidden
    part is safe. Extend only into that occluder, up to one large warning radius.
    This is a conservative envelope, not a claimed reconstruction of the shape.
    """
    if panel is None or not raw.any():return raw
    height,width=raw.shape
    _,top,right,bottom=[round(v*(width if i%2==0 else height)) for i,v in enumerate(panel)]
    obscured=np.zeros_like(raw)
    obscured[max(round(height*.27),top-46):min(round(height*.76),bottom+12),:min(width,right+10)]=255
    edge=cv2.dilate(obscured,np.ones((7,7),np.uint8))
    touching=cv2.bitwise_and(raw,edge)
    if not touching.any():return raw
    x,y,w,h=cv2.boundingRect(touching)
    sl=np.s_[max(0,y-220):min(height,y+h+220),max(0,x-220):min(width,x+w+220)]
    distance=cv2.distanceTransform((touching[sl]==0).astype(np.uint8),cv2.DIST_L2,5)
    result=raw.copy()
    result[sl][(distance<=220)&(obscured[sl]>0)&(allowed[sl]==0)]=255
    return result


@lru_cache(maxsize=1)
def ring_directions():
    theta=np.arange(360)*np.pi/180
    return np.column_stack((np.cos(theta),np.sin(theta))).astype(np.float32)


@lru_cache(maxsize=2)
def fixed_ring_geometry(candidates,width,height,scale):
    """Fixed character-centred sample positions, never cached image evidence."""
    candidate=np.asarray(candidates,dtype=np.float32)
    unit=ring_directions()
    cx,cy=candidate[:,0,None,None],candidate[:,1,None,None]
    radii=candidate[:,2,None,None]
    ux,uy=unit[None,:,0,None],unit[None,:,1,None]
    offsets=(np.array([-4,0,4,14,22,-14,-22],np.float32)*scale)[None,None,:]
    x=np.rint(ne.evaluate('cx+ux*(radii+offsets)',optimization='moderate')).astype(np.int32)
    y=np.rint(ne.evaluate('cy+uy*(radii+offsets)',optimization='moderate')).astype(np.int32)
    valid=ne.evaluate('(x>=0)&(x<width)&(y>=0)&(y<height)')
    np.clip(x,0,width-1,out=x);np.clip(y,0,height-1,out=y)
    return candidate,y*width+x,valid


def target_marker_pixels(rgb,scale=1.):
    """Exclude compact filled red target ovals from warning arc proposals."""
    r,g,b=rgb.transpose(2,0,1)
    red=ne.evaluate('(r>100)&(g<85)&(b<100)&(r-g>60)').astype(np.uint8)
    result=np.zeros_like(red)
    # Recognize the original components as well as repaired ones. Closing can
    # join an otherwise clear target oval to a boss's red armour, making the
    # merged component too tall and accidentally admitting the oval as danger.
    for pixels in (red,cv2.morphologyEx(red,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))):
        _,labels,stats,_=cv2.connectedComponentsWithStats(pixels)
        for index,(x,y,w,h,area) in enumerate(stats[1:],1):
            # A thin warning arc has too little filled area, even when actors
            # hide its upper half. Large fills use the floor detector.
            if (50*scale<=w<=240*scale and 12*scale<=h<=110*scale and
                    w>=h*1.3 and area>=700*scale**2 and area/(w*h)>=.25):
                result[labels==index]=1
    # Include the softened edge and adjacent warm spell halo: those pixels can
    # otherwise fit a much taller warning circle around a flat target marker.
    return cv2.dilate(result,np.ones((round(33*scale)|1,)*2,np.uint8))>0


def sector_rim_arcs(rgb,background,allowed,walkable,anchor,scale=.5,*,clear_before=None,onsets=None):
    """Propose a distant saturated cone rim, never the close target oval.

    Cone lead-ins use an opaque red gradient instead of the pink circular
    warning texture. Require mapped clear floor beyond its edge; growth on
    distinct registered frames must still confirm these proposals. A broad
    same-pixel transition from recently registered clear floor can independently
    confirm the current sweep when an intermediate red frame was skipped.
    """
    r,g,b=rgb.astype(np.float32).transpose(2,0,1)
    br,bg,bb=background.astype(np.float32).transpose(2,0,1)
    red=((r>140)&(r>br*.72)&(r-g>70)&(g<bg*.65)&(b<bb*.65)&
         (allowed>0)&(walkable>0))
    clear=(colour_distance(rgb,background)<28)&(allowed>0)&(walkable>0)
    # The cone's first sweep is smaller and grows much faster than a circular
    # rim. Retain its exposed 70-105px edge instead of first seeing it midway
    # through the animation. The close permanent target oval remains excluded.
    candidates=tuple((*anchor,r*scale) for r in range(70,241,5))
    _,indices,valid=fixed_ring_geometry(candidates,rgb.shape[1],rgb.shape[0],scale)
    hit=(valid[:,:,:3]&np.take(red,indices[:,:,:3])).any(axis=2)
    outside=(valid[:,:,3:5]&np.take(clear,indices[:,:,3:5])).all(axis=2)
    support=hit&outside
    counts=support.sum(axis=1)
    if not len(counts) or counts.max()<25:return []
    k=int(counts.argmax())
    # Full target ellipses centred under the character are too close. A
    # distant saturated body/marker must not masquerade as a full circle.
    if counts[k]>95:return []
    if onsets is not None and clear_before is not None and candidates[k][2]>=90*scale:
        # Test the same radial offset for current red and prior clear. A nearby
        # clear sample must not corroborate an unchanged red target edge.
        rim=indices[k,:,:3]
        fresh=(valid[k,:,:3]&np.take(red,rim)&(np.take(clear_before,rim)>0)).any(axis=1)&outside[k]
        count=int(fresh.sum())
        if count>=20 and count>=counts[k]*.60:
            edges=np.flatnonzero(np.diff(np.pad(np.tile(fresh,2),(1,1)).astype(np.int8)))
            longest=int((edges[1::2]-edges[::2]).max()) if len(edges) else 0
            strong=count>=30 and count>=counts[k]*.85 and longest>=25
            # Close attack slashes can also replace recently clear pixels.
            # Partly occluded support needs a rim beyond that compact region;
            # retain the stronger original admission for smaller true sweeps.
            distant=candidates[k][2]>=110*scale and longest>=18
            if strong or distant:
                # Raw angular bins, with no gap closing or new source clock.
                onsets.append(candidates[k])
    # A partly hidden first sweep can have fewer current bins when the same
    # pixels independently changed from mapped clear floor. Such an onset does
    # not lower the ordinary proposal minimum used for temporal growth.
    return [(*candidates[k],support[k])] if counts[k]>=30 else []


def warning_surface(walkable,scale=1.):
    """Observe warning rims painted beyond a path's collision boundary.

    This mask is perception-only. The original collision grid still governs
    destinations and routes. Restrict the extra scenery to 120 screen pixels
    around actual walkable cells, rather than admitting distant map/HUD art.
    """
    if not np.any(walkable):return walkable.copy()
    distance=cv2.distanceTransform((walkable==0).astype(np.uint8),cv2.DIST_L2,5)
    return (distance<=120*scale).astype(np.uint8)*255


def prepare_ring_pixels(rgb,background,allowed,walkable,glow,scale):
    """Frame-only ring colour and Hough work, before seed/history admission."""
    current=cv2.GaussianBlur(rgb.astype(np.float32,copy=False),(3,3),0)
    background=background.astype(np.float32,copy=False)
    normal=cv2.GaussianBlur(background,(3,3),0)
    r,g,b=current.transpose(2,0,1);br,bg,bb=normal.transpose(2,0,1)
    gr=ne.evaluate('g/where(bg>30,bg,30)');bl=ne.evaluate('b/where(bb>30,bb,30)');ratio=(gr+bl)/2
    # A gold healing dome can darken the floor and shift its colour ratios too.
    # Require red in the visible rim itself, not just a relative change from
    # gray scenery; the dome's brown edge has little red-green separation.
    tint=ne.evaluate('(r-g>20)&(r-br*ratio>12)&(abs(gr-bl)<.16)&(ratio>.25)&(ratio<.97)&(r>80)&((r-g)-(br-bg)>10)')
    warm=warm_floor_warning(current,normal)
    # On the bright ship deck the first thin warning rim darkens red as well
    # as green/blue. It is still substantially redder than the mapped floor.
    # This only proposes an arc; clear outer floor and observed expansion must
    # independently confirm it. Do not broaden the filled-area colour test.
    # Preserve the first one-pixel deck rim before the extra smoothing used
    # by the general red detector. Saturated target-marker red is excluded.
    rr,rg,rb=rgb.transpose(2,0,1)
    nr,ng,nb=background.astype(np.float32,copy=False).transpose(2,0,1)
    brown=ne.evaluate('(nr>130)&(ng>85)&(nr-ng>20)&(rr>nr*.55)&(rr<nr*.95)&'
                      '(rg<ng*.8)&(rg>ng*.30)&(rr/where(nr>1,nr,1)-rg/where(ng>1,ng,1)>.18)&'
                      '(rb<nb*.9+8)&(rr-rg>25)')
    warm|=brown
    tint|=warm
    # A moving target oval can fit successively larger circles despite never
    # being a warning. Remove its pixels before either Hough or tracked seeds.
    observed=warning_surface(walkable,scale)
    mask=(tint&(observed>0)&(allowed>0)&~glow&~target_marker_pixels(rgb,scale)).astype(np.uint8)*255
    # The first expanding rim can be only one analysis pixel thick. Opening
    # erases that evidence before it reaches the temporal geometry check.
    vote=mask.copy()
    vote[((np.abs(gr-bl)>=.08)|(ratio<=.35))&~warm]=0
    vote=cv2.morphologyEx(vote,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    # Keep neighbouring centre proposals: a short occluded arc otherwise lets
    # one inaccurate small circle suppress the actual expanding warning.
    # Search exposed arcs around the party on every frame. Fitting a whole
    # contour as an ellipse loses short rims joined to overlapping characters.
    # The detailed worker also searches the wider visible floor; both paths
    # retain the same independent colour, floor and temporal confirmation.
    circles=cv2.HoughCircles(vote,cv2.HOUGH_GRADIENT,1.5,20*scale,param1=100,param2=14*scale,minRadius=round(45*scale),maxRadius=round(220*scale))
    circles=tuple(tuple(float(v) for v in row) for row in circles[0][:48]) if circles is not None else ()
    extra_circles=()
    # Red actor/target pixels can dominate the vote and displace a thin brown
    # deck rim's centre. Independently propose that rim, then require the same
    # floor, arc and temporal checks as every other candidate.
    brown_vote=(brown&(mask>0)).astype(np.uint8)*255
    if np.count_nonzero(brown_vote)>=30:
        brown_vote=cv2.morphologyEx(brown_vote,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        extra=cv2.HoughCircles(brown_vote,cv2.HOUGH_GRADIENT,1.5,10*scale,param1=100,param2=10*scale,
                               minRadius=round(70*scale),maxRadius=round(180*scale))
        if extra is not None:extra_circles=tuple(tuple(float(v) for v in row) for row in extra[0][:32])
    return RingPixels(rgb,glow,mask,colour_distance(current,normal)<30,gr,bl,brown,
                      brown&(ng>nb*2),circles,extra_circles)


def warning_rings(rgb,background,allowed,walkable,glow,scale=1.,seeds=(),clear_before=None,onsets=None,anchor=None,search=True,arcs=None,recovery_before=None,strong_onsets=None,*,_preparation=None):
    """Propose partial circles; independent temporal evidence must confirm them.

    Require map-relative red tint on the arc and unchanged visible floor just
    outside it. Scattered coloured characters cannot supply a continuous arc.
    This supplements the generic sector/rectangle/fill detector.
    """
    pixels=_preparation.pixels if _preparation is not None else None
    if pixels is None:
        pixels=prepare_ring_pixels(rgb,background,allowed,walkable,glow,scale)
        if _preparation is not None:
            pixels=pixels.immutable()
            _preparation.pixels=pixels
    mask,agreement,gr,bl,brown=pixels.mask,pixels.agreement,pixels.gr,pixels.bl,pixels.brown
    candidates=list(pixels.circles[:(48 if search else 24)])
    candidates.extend(pixels.extra)
    dynamic_count=len(candidates)
    # Occlusion can break the Hough vote even while the known arc remains visible.
    # A tracked centre only proposes a search; fresh floor/arc evidence is required.
    if search:candidates.extend((x,y,r+delta*scale) for x,y,r in seeds for delta in (-5,0,5,10,15,20,30))
    else:candidates.extend(seeds)
    unit=ring_directions();height,width=mask.shape;result=[]
    if candidates:
        # Cache the fixed anchor separately from this frame's moving proposals;
        # otherwise one new Hough candidate invalidates all its sample geometry.
        # Only positions are cached. Every colour/floor test reads this frame.
        key=tuple(tuple(float(v) for v in row) for row in candidates)
        if search:candidate,index,valid=fixed_ring_geometry.__wrapped__(key,width,height,scale)
        else:
            pieces=[]
            if dynamic_count:pieces.append(fixed_ring_geometry.__wrapped__(key[:dynamic_count],width,height,scale))
            if key[dynamic_count:]:pieces.append(fixed_ring_geometry(key[dynamic_count:],width,height,scale))
            candidate,index,valid=(tuple(np.concatenate(rows) for rows in zip(*pieces)) if len(pieces)>1 else pieces[0])
        visible=valid&(np.take(allowed,index)>0)
        hit=(visible[:,:,:3]&(np.take(mask,index[:,:,:3])>0)).any(axis=2)
        outside=(visible[:,:,3:5]&np.take(agreement,index[:,:,3:5])).all(axis=2)
        support=cv2.morphologyEx((hit&outside).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((1,7),np.uint8))>0
        wrapped=np.pad(np.tile(support,(1,2)),((0,0),(1,1)))
        edges=np.flatnonzero(np.diff(wrapped.ravel()))
        starts,ends=edges[::2],edges[1::2]
        longest=np.zeros(len(candidate),np.int32)
        np.maximum.at(longest,starts//wrapped.shape[1],ends-starts)
        counts=support.sum(axis=1)
        if (clear_before is not None or recovery_before is not None) and onsets is not None:
            # A newly appearing red rim also has temporal evidence: the same
            # registered arc was visible ordinary floor on a recent frame.
            # Require broad new arc support, not one new red patch or target ring.
            before=(np.take(clear_before,index[:,:,:3])>0 if clear_before is not None else np.zeros(index[:,:,:3].shape,bool))
            # The same clear-to-red transition applies to stone and sand as
            # well as the ship deck. The proposal mask already requires a
            # map-relative tint and excludes target ovals and spell glow.
            onset_pixels=(mask>0)&((np.abs(gr-bl)<.08)|brown)
            # A first thin rim exposes floor on both sides. Opaque characters
            # can also fit an arc, but cannot supply its clear inner floor.
            inside=(visible[:,:,5:]&np.take(agreement,index[:,:,5:])).any(axis=2)
            deck=pixels.deck
            waiver=np.take(deck,index[:,:,:3])
            if anchor is not None:
                centred=np.linalg.norm(candidate[:,:2]-anchor,axis=1)<=3*scale
                small=centred&(candidate[:,2]>=55*scale)&(candidate[:,2]<=80*scale)
                waiver|=small[:,None,None]&np.take(brown,index[:,:,:3])
            rim_floor=inside[:,:,None]|waiver
            floor_hits=visible[:,:,:3]&np.take(onset_pixels,index[:,:,:3])&rim_floor
            newly=(floor_hits&before).any(axis=2)&outside
            raw_new_counts=newly.sum(axis=1)
            newly=cv2.morphologyEx(newly.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((1,7),np.uint8))>0
            wrapped_new=np.pad(np.tile(newly,(1,2)),((0,0),(1,1)))
            boundaries=np.flatnonzero(np.diff(wrapped_new.ravel()))
            new_run=np.zeros(len(candidate),np.int32)
            np.maximum.at(new_run,boundaries[::2]//wrapped_new.shape[1],boundaries[1::2]-boundaries[::2])
            new_counts=newly.sum(axis=1)
            # Broad current floor geometry can corroborate a shorter new arc
            # when skipped video frames leave only partial recent clear floor.
            # Unlike ordinary support, every current hit keeps the onset's
            # inner-floor/deck test. Temporal evidence still reads the same
            # sampled pixels from independently registered recent clear masks.
            # Geometry/runs keep the existing 7-sample closing; the separate
            # raw count prevents bridged temporal gaps supplying corroboration.
            # Angular bins may sample duplicate pixels, so neither count is a
            # count of independent pixels or a claim of physical motion.
            current_floor=cv2.morphologyEx(floor_hits.any(axis=2).astype(np.uint8)*outside,
                cv2.MORPH_CLOSE,np.ones((1,7),np.uint8))>0
            floor_counts=current_floor.sum(axis=1)
            wrapped_floor=np.pad(np.tile(current_floor,(1,2)),((0,0),(1,1)))
            floor_edges=np.flatnonzero(np.diff(wrapped_floor.ravel()))
            floor_run=np.zeros(len(candidate),np.int32)
            np.maximum.at(floor_run,floor_edges[::2]//wrapped_floor.shape[1],floor_edges[1::2]-floor_edges[::2])
            strong_floor=(candidate[:,2]>=90*scale)&(floor_counts>=100)&(floor_run>=65)&(raw_new_counts>=20)&(new_counts>=20)&(new_run>=12)
            large=(candidate[:,2]>=90*scale)&(counts>=60)&(longest>=40)&(new_counts>=50)&(new_run>=35)
            # The first Ed Van pulse can fit an 84px radius before it reaches
            # the larger threshold. Smaller rims require a substantially longer
            # continuous new arc, not merely a lower size cutoff.
            early=(candidate[:,2]>=80*scale)&(counts>=75)&(longest>=60)&(new_counts>=65)&(new_run>=55)
            # A newly expanding warning starts small. A broad, continuous
            # clear-to-rim transition can establish it before the large radius;
            # permanent target ovals are excluded before this geometry stage.
            compact=(candidate[:,2]>=55*scale)&(counts>=75)&(longest>=65)&(new_counts>=60)&(new_run>=55)
            qualified=large|early|compact|strong_floor
            if recovery_before is not None:
                # Recovery-only evidence: a recent failed registration may
                # hide the first broad rim. Keep the ordinary .25s paths above
                # unchanged. This input is separately source-aged by the
                # scanner and available for just the first recovered frame.
                # Read raw warm-deck pixels before angular closing; no bridged
                # bins may supply the bulk of clear-to-tint corroboration.
                recovery_hits=floor_hits&np.take(deck,index[:,:,:3])&(np.take(recovery_before,index[:,:,:3])>0)
                recovery_raw=recovery_hits.any(axis=2)&outside
                recovery_closed=cv2.morphologyEx(recovery_raw.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((1,7),np.uint8))>0
                recovery_wrapped=np.pad(np.tile(recovery_closed,(1,2)),((0,0),(1,1)))
                recovery_edges=np.flatnonzero(np.diff(recovery_wrapped.ravel()))
                recovery_run=np.zeros(len(candidate),np.int32)
                np.maximum.at(recovery_run,recovery_edges[::2]//recovery_wrapped.shape[1],recovery_edges[1::2]-recovery_edges[::2])
                recovery_compact=((candidate[:,2]>=55*scale)&(candidate[:,2]<80*scale)&
                    ((hit&outside).sum(axis=1)>=60)&(counts>=65)&(longest>=65)&
                    (recovery_raw.sum(axis=1)>=55)&(recovery_closed.sum(axis=1)>=60)&(recovery_run>=55))
                qualified|=recovery_compact
            if anchor is not None:
                # A small warning aimed exactly at the character may overlap
                # its existing target marker. Require a broad continuous rim,
                # plus a newly exposed floor arc at that independently supplied
                # centre; arbitrary actor-shaped arcs keep the stricter test.
                centered=np.linalg.norm(candidate[:,:2]-anchor,axis=1)<=3*scale
                qualified|=(centered&(candidate[:,2]>=55*scale)&(candidate[:,2]<=80*scale)&
                            (counts>=80)&(longest>=65)&(new_counts>=30)&(new_run>=25))
            for k in np.flatnonzero(qualified):
                # A small ring also fits weak, larger off-centre circles. Its
                # much stronger small-radius fit must win that ambiguity.
                smaller=(candidate[:,2]<candidate[k,2]-4*scale)&(counts>counts[k]*1.4)
                nearby=np.linalg.norm(candidate[:,:2]-candidate[k,:2],axis=1)<candidate[k,2]*.5
                if (smaller&nearby).any():qualified[k]=False
            for k in np.flatnonzero(qualified):
                onsets.append(tuple(float(v) for v in candidate[k]))
            if strong_onsets is not None and clear_before is not None:
                # A compact follower rim may expose only one pulse before
                # actors or healing effects cover it. Its first observation
                # needs stronger actual clear-to-tint evidence than the
                # ordinary (angularly closed) compact proposal: both inner
                # and outer floor samples, 80 raw bins with a 40-bin raw run,
                # or 60 raw bins with a more continuous 50-bin raw run.
                # Bins can repeat raster pixels; this is a sensitivity tier,
                # not proof of the effect's identity or physical expansion.
                eligible=np.flatnonzero(qualified&(candidate[:,2]>=55*scale)&(candidate[:,2]<80*scale))
                for k in eligible:
                    inner=(visible[k,:,5:]&np.take(agreement,index[k,:,5:])).all(axis=1)
                    fresh=(floor_hits[k]&before[k]).any(axis=1)&outside[k]&inner
                    raw_count=np.count_nonzero(fresh)
                    if raw_count<60:continue
                    edges=np.flatnonzero(np.diff(np.pad(np.tile(fresh,2),(1,1)).astype(np.int8)))
                    run=np.max(edges[1::2]-edges[::2]) if len(edges) else 0
                    if (raw_count>=80 and run>=40) or (raw_count>=60 and run>=50):
                        strong_onsets.append(tuple(float(v) for v in candidate[k]))
        for k in np.flatnonzero((counts>=40)&(longest>=30)):
            x,y,radius=candidate[k]
            result.append((float(x),float(y),float(radius),int(counts[k]),int(longest[k])))
    # Keep the best-supported radius per centre, not every search alternative.
    selected=[]
    def rank(row):
        stable=any(math.dist(row[:2],seed[:2])<scale for seed in seeds)
        return -(row[3]+(20 if stable else 0))
    for proposal in sorted(result,key=rank):
        if all(math.dist(proposal[:2],old[:2])>18*scale for old in selected):selected.append(proposal)
    # One static large rim can also fit several smaller, off-centre circles.
    # Refining those weak fits on the next frame must not invent expansion.
    selected=[row for row in selected if not any(
        other[2]>row[2]+8*scale and other[3]>row[3]*1.25 and
        math.dist(other[:2],row[:2])<other[2]*.35 for other in selected)][:6]
    if arcs is not None and anchor is not None:
        # An off-centre fit on an actor can outrank the independently supplied
        # character centre. Do not let it erase that centre's temporal arc
        # evidence. Keep only its strongest radius, so a static thick edge
        # cannot manufacture expansion between alternatives in one frame.
        anchored=np.flatnonzero((np.linalg.norm(candidate[:,:2]-anchor,axis=1)<.001)&
            (candidate[:,2]>=90*scale)&(candidate[:,2]<=180*scale)&(counts>=30)&(longest>=12)) if candidates else []
        if len(anchored):
            k=max(anchored,key=lambda i:counts[i])
            x,y,radius=candidate[k]
            arcs.append((x,y,radius,support[k].copy()))
    return selected


def warning_outlines(image,allowed,background=None,scale=1.):
    """Large enclosed flashing outlines, before fill; small target rings are excluded.

    A broken arc is deliberately insufficient: spell slashes have similar colours.
    The map comparison rejects permanent red scenery where a reference is available.
    """
    rgb=np.asarray(image.convert('RGB'),dtype=np.int16)
    r,g,b=cv2.split(rgb)
    red=(r>145)&(r-g>22)&(r-b>8)&(b>g*.65)
    if background is not None:
        normal=background.astype(np.int16)
        red&=(r-g)-(normal[:,:,0]-normal[:,:,1])>15
    mask=(red&(allowed>0)).astype(np.uint8)*255
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours,hierarchy=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    result=np.zeros_like(mask)
    if hierarchy is None:return result
    for i,contour in enumerate(contours):
        child=hierarchy[0,i,2]
        if hierarchy[0,i,3]!=-1 or child<0:continue
        x,y,w,h=cv2.boundingRect(contour)
        area=cv2.contourArea(contour)
        if max(w,h)<170*scale or min(w,h)<85*scale or area<10000*scale**2:continue
        hole=max((cv2.contourArea(contours[j]) for j in range(len(contours)) if hierarchy[0,j,3]==i),default=0)
        if hole/area<.55:continue
        cv2.drawContours(result,[contour],-1,255,cv2.FILLED)
    return cv2.bitwise_and(result,allowed)


def analysis_box(allowed):
    """Avoid processing excluded HUD pixels; padding preserves filter neighborhoods."""
    x,y,w,h=cv2.boundingRect(allowed)
    height,width=allowed.shape
    box=(max(0,x-24),max(0,y-24),min(width,x+w+24),min(height,y+h+24))
    return box if w and h and (box[2]-box[0])*(box[3]-box[1])<width*height*.8 else None


def filled_regions(pixels,allowed,allow_clipped=False,min_area=2500,min_width=65,fragments=False,scale=1.,opening=7):
    pixels=cv2.bitwise_and(pixels,allowed)
    # Thin permanent target rings and isolated damage text do not survive this step.
    clean=cv2.morphologyEx(pixels,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(round(opening*scale)|1,)*2))
    clean=cv2.morphologyEx(clean,cv2.MORPH_CLOSE,np.ones((round(11*scale)|1,)*2,np.uint8))
    count,labels,stats,centers=cv2.connectedComponentsWithStats(clean)
    result=np.zeros_like(clean)
    boundary=(cv2.distanceTransform((allowed>0).astype(np.uint8),cv2.DIST_L2,5)<=3) if allow_clipped else None
    for label in range(1,count):
        x,y,w,h,area=stats[label]
        if w<min_width*scale or h<30*scale or area<min_area*scale**2:
            continue
        points=np.column_stack(np.where(labels==label)[::-1]).astype(np.int32)
        hull=cv2.convexHull(points)
        # Only relax density for map-colour warnings demonstrably clipped by the
        # excluded UI boundary. Ordinary red attack arcs remain on the strict path.
        if area/(w*h)<.46:
            clipped=boundary is not None and np.count_nonzero(boundary[points[:,1],points[:,0]])>=20*scale
            coherent=fragments and max(w,h)/min(w,h)<3 and area/max(1,cv2.contourArea(hull))>=.65
            # Broad exposed cone sides can wrap around the party. Preserve
            # large compact fragments for temporal checking despite the hole.
            coherent|=(fragments and area>=3000*scale**2 and max(w,h)/min(w,h)<2.5 and
                       area/(w*h)>=.25 and area/max(1,cv2.contourArea(hull))>=.55)
            if not coherent and (not clipped or area<5000*scale**2 or area/max(1,cv2.contourArea(hull))<.60): continue
        cv2.fillConvexPoly(result,hull,255)
    return result


def plausible_ground(image, allowed):
    """Visible neutral stone or light earth; appearance alone is not collision data."""
    rgb=np.asarray(image.convert('RGB'))
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    h,s,v=hsv[:,:,0],hsv[:,:,1],hsv[:,:,2]
    neutral=(s<65)&(v>115)
    earth=(h>=11)&(h<=35)&(s<180)&(v>160)
    ground=((neutral|earth)&(allowed>0)).astype(np.uint8)*255
    # Require an open patch instead of one bright pixel on a wall or character.
    density=cv2.boxFilter(ground.astype(np.float32)/255,-1,(25,25))
    return (density>.82).astype(np.uint8)*255


def visible_map_ground(image,background,allowed):
    """A walkable cell beneath a character is not a ground-click target.

    Require a broad patch matching registered scenery, not just its collision cell.
    This also excludes health bars, names, spell effects and interactable actors.
    """
    box=analysis_box(allowed)
    if box is not None:
        x,y,right,bottom=box;sl=np.s_[y:bottom,x:right]
        result=np.zeros_like(allowed)
        result[sl]=visible_map_ground(image.crop(box),background[sl],allowed[sl])
        return result
    current=cv2.GaussianBlur(np.asarray(image.convert('RGB'),dtype=np.float32),(5,5),0)
    normal=cv2.GaussianBlur(background.astype(np.float32),(5,5),0)
    red,green,blue=cv2.split(cv2.absdiff(current,normal))
    agreement=(cv2.max(cv2.max(red,green),blue)<38).astype(np.float32)
    density=cv2.boxFilter(agreement,-1,(41,41))
    return ((density>.90)&(agreement>0)&(allowed>0)).astype(np.uint8)*255


def party_positions(image,allowed,anchor,max_distance=330):
    """Estimate friendly feet below green health bars; never assume all are visible."""
    box=analysis_box(allowed)
    if box is not None:
        x,y,right,bottom=box
        return tuple((px+x,py+y) for px,py in party_positions(image.crop(box),allowed[y:bottom,x:right],(anchor[0]-x,anchor[1]-y),max_distance)
                     if 0<=px+x<image.width and 0<=py+y<image.height)
    rgb=np.asarray(image if image.mode=='RGB' else image.convert('RGB'))
    r,g,b=cv2.split(rgb)
    # Saturation preserves these positive signed-difference thresholds while
    # avoiding full-frame int16 copies. Plain uint8 subtraction would wrap.
    green=((g>155)&(cv2.subtract(g,r)>45)&(cv2.subtract(g,b)>35)&(allowed>0)).astype(np.uint8)*255
    bars=cv2.morphologyEx(green,cv2.MORPH_OPEN,np.ones((2,25),np.uint8))
    count,labels,stats,centers=cv2.connectedComponentsWithStats(bars)
    points=[]
    for x,y,w,h,area in stats[1:]:
        if 32<=w<=135 and 2<=h<=12:
            # Green name letters and scenery can form short horizontal blobs.
            # A health fill has dark borders above and below; otherwise a solo
            # character can acquire several imaginary followers in the planner.
            if y<3 or y+h+3>rgb.shape[0]:continue
            dark=rgb[max(0,y-3):y+h+3,x:x+w].max(axis=2)<95
            if dark[:3].mean(axis=1).max()<.65 or dark[-3:].mean(axis=1).max()<.65:continue
            # At the normalized 780px width the floating party bars sit about
            # 170px above the feet (including the name/icon overhead). The
            # former 65px offset placed followers near their own HP labels,
            # underestimating clearance on the lower side of a warning.
            p=(int(x+w/2),int(y+170))
            if math.dist(p,anchor)<max_distance and all(math.dist(p,q)>25 for q in points): points.append(p)
    return tuple(sorted(points,key=lambda p:math.dist(p,anchor))[:5])


@lru_cache(maxsize=1)
def escape_offsets():
    distances=np.repeat(np.arange(160,401,16),48)
    angles=np.tile(np.linspace(0,2*math.pi,48,endpoint=False),16)
    return distances,np.column_stack((distances*np.cos(angles),distances*np.sin(angles)))


@lru_cache(maxsize=8)
def escape_route_samples(anchor,size):
    """Ray coordinates depend on viewport geometry, not the current map."""
    distances,offsets=escape_offsets()
    points=np.rint(offsets+anchor).astype(int)
    w,h=size
    inside=(points[:,0]>=15)&(points[:,0]<w-15)&(points[:,1]>=15)&(points[:,1]<h-15)
    points=points[inside];distances=distances[inside]
    # Sample every pixel or finer, including terrain hidden under party sprites.
    lines=np.rint(np.array(anchor)+(points-np.array(anchor))[:,None,:]*np.linspace(0,1,401)[None,:,None]).astype(int)
    return points,distances,lines


def prepare_escape_routes(ground,anchor,size):
    """Recheck all cached rays against this frame's registered terrain."""
    points,distances,lines=escape_route_samples(tuple(anchor),tuple(size))
    clear=ground[lines[:,:,1],lines[:,:,0]].all(axis=1)
    return points[clear],distances[clear]


def mapped_destination(safe,clearance,anchor,party,party_radius,preferred,routes):
    points,distances=routes
    if not len(points):return None,False
    take=safe[points[:,1],points[:,0]]
    points,distances=points[take],distances[take]
    if not len(points):return None,False
    h,w=safe.shape;ax,ay=anchor
    # Allow for arrival tolerance and follower lag beyond nominal safe ground.
    formation=clearance[points[:,1],points[:,0]]-(party_radius+45)
    current=float(clearance[ay,ax])-(party_radius+45)
    for px,py in tuple(party)+(anchor,):
        shifted=points+np.array([px-ax,py-ay])
        inside=(shifted[:,0]>=0)&(shifted[:,0]<w)&(shifted[:,1]>=0)&(shifted[:,1]<h)
        values=np.full(len(points),-np.inf)
        values[inside]=clearance[shifted[inside,1],shifted[inside,0]]-80
        formation=np.minimum(formation,values)
        current=min(current,float(clearance[py,px])-80)
    penalty=np.zeros(len(points))
    if preferred is not None and math.dist(preferred,anchor)>60:
        direction=np.array(preferred)-anchor
        cosine=((points-anchor)@direction)/(distances*np.linalg.norm(direction))
        penalty=200*(1-np.clip(cosine,-1,1))
    complete=formation>=0
    # Keep a verified destination in map space through the entire dodge. Picking
    # another "shortest" ray on each frame can shorten or reverse the retreat
    # while the tank is still following. This never bypasses clearance checks.
    if preferred is not None:
        same=np.linalg.norm(points-np.asarray(preferred),axis=1)<1
        if (complete&same).any():
            return tuple(int(v) for v in points[np.flatnonzero(complete&same)[0]]),True
        # A growing warning can temporarily make full formation clearance
        # impossible in the visible corridor. Keep gaining distance on the
        # same verified ray instead of reversing toward another target.
        progressing=same&(formation-current>=40)&(distances>=60)
        if progressing.any():
            return tuple(int(v) for v in points[np.flatnonzero(progressing)[0]]),False
    if complete.any():
        scores=np.where(complete,distances-np.minimum(formation,100)*.12+penalty,np.inf)
        return tuple(int(v) for v in points[np.argmin(scores)]),True
    gain=formation-current
    if (gain>=40).any():
        scores=np.where(gain>=40,gain-penalty*.25,-np.inf)
        return tuple(int(v) for v in points[np.argmax(scores)]),False
    return None,False


def prepare_destination_fields(image,allowed,danger,mapped_ground=None,clickable_ground=None,*,clearance=None):
    """Prepare fields for ordered queries on these same current-frame inputs."""
    if mapped_ground is None:
        ground=plausible_ground(image,allowed)
    else:
        # The map remains readable beneath characters, red fill, and spell effects.
        # A clear 23-pixel square guarantees the existing 12-pixel obstacle
        # margin, conservatively rejecting some diagonal corners as well. A
        # binary erosion is much cheaper than another full-frame distance field.
        interior=cv2.erode((mapped_ground>0).astype(np.uint8),np.ones((23,23),np.uint8))
        ground=((interior>0)&(allowed>0)).astype(np.uint8)*255
    if clearance is None:
        clearance=cv2.distanceTransform((danger==0).astype(np.uint8),cv2.DIST_L2,5)
    safe=(ground>0)&(clearance>=32)
    if clickable_ground is not None: safe&=clickable_ground>0
    return safe,clearance,ground


def choose_destination(image, allowed, danger, anchor, party=(), party_radius=140, mapped_ground=None,clickable_ground=None,preferred=None,routes=None,*,retain_preferred=True,prepared_fields=None):
    # A caller may reuse fields only while its image, terrain, allowed mask,
    # hazard and clickable mask remain the same. Nothing is cached here.
    safe,clearance,ground=(prepare_destination_fields(image,allowed,danger,mapped_ground,clickable_ground)
                    if prepared_fields is None else prepared_fields)
    if mapped_ground is not None:
        routes=routes if routes is not None else prepare_escape_routes(mapped_ground,anchor,image.size)
        if preferred is not None and retain_preferred:
            x,y=np.rint(preferred).astype(int)
            distance=math.dist(anchor,(x,y))
            if 0<=x<image.width and 0<=y<image.height and distance<=450:
                line=np.rint(np.linspace(anchor,(x,y),max(2,math.ceil(distance)+1))).astype(int)
                if mapped_ground[line[:,1],line[:,0]].all():
                    routes=(np.vstack((routes[0],(x,y))),np.append(routes[1],distance))
        return mapped_destination(safe,clearance,anchor,party,party_radius,preferred,routes)
    ax,ay=anchor
    best=None; progress=None
    observed=tuple(party)+(anchor,)
    def formation_clearance(x,y):
        values=[]
        for px,py in observed:
            tx=px+x-ax;ty=py+y-ay
            if not (0<=tx<image.width and 0<=ty<image.height): return -float('inf')
            values.append(float(clearance[ty,tx])-80)
        # Occluded health bars must not shrink the clearance to the healer alone.
        values.append(float(clearance[y,x])-(party_radius+45))
        return min(values)
    current=formation_clearance(ax,ay)
    for distance in range(160,401,16):
        for angle in np.linspace(0,2*math.pi,48,endpoint=False):
            x=round(ax+distance*math.cos(angle)); y=round(ay+distance*math.sin(angle))
            if not (15<=x<image.width-15 and 15<=y<image.height-15) or not safe[y,x]:
                continue
            # Map-backed routes check the complete segment, including the obscured
            # area around the party. A red warning never makes a wall traversable.
            route=[]
            fractions=(np.linspace(0,1,math.ceil(distance/5)+1) if mapped_ground is not None
                       else np.linspace(min(.85,85/distance),1,14))
            for fraction in fractions:
                px=round(ax+(x-ax)*fraction); py=round(ay+(y-ay)*fraction)
                route.append(bool(mapped_ground[py,px]) if mapped_ground is not None
                             else bool(ground[py,px] or danger[py,px]))
            route_clear=all(route) if mapped_ground is not None else sum(route)/len(route)>=.80
            if not route_clear:
                continue
            group_clearance=formation_clearance(x,y)
            score=distance-min(group_clearance,100)*.12
            # A growing/partly hidden warning must not alternate escape directions.
            # Preference never bypasses current ground, route or clearance checks.
            if preferred is not None and math.dist(preferred,anchor)>60:
                dx,dy=preferred[0]-ax,preferred[1]-ay
                cosine=((x-ax)*dx+(y-ay)*dy)/(distance*math.hypot(dx,dy))
                score+=200*(1-max(-1,min(1,cosine)))
            if group_clearance>=0 and (best is None or score<best[0]): best=(score,(x,y))
            gain=group_clearance-current
            if gain>=40 and (progress is None or gain>progress[0]): progress=(gain,(x,y))
    if best: return best[1],True
    # A narrow visible corridor can require more than one move. Never declare safety here.
    return (progress[1],False) if progress else (None,False)


class AvoidanceObserver:
    def __init__(self, panel, anchor=(.5,.53),party_radius=140,navigator=None,joystick=False):
        self.panel=panel
        self.anchor_fraction=anchor
        self.party_radius=party_radius
        self.navigator=navigator
        self.joystick=joystick
        self.reset()

    def reset(self):
        from .leader import LeaderPosition
        self.leader=LeaderPosition()
        self.leader_verified=False
        self.previous=None
        self.previous_time=None
        self.confirmed_at=None
        self.last_danger=None
        self.clear_since=None
        self.previous_had_warning=None
        self.diagnostic={}
        self.current_view=None
        self.escape_world=None
        self.route_geometry=None

    def update(self,image,now,fast_warning=None,map_view=None,evidence=None,captured=None,raw_warning=None,map_managed=False):
        allowed=world_mask(image.size,self.panel)
        observed=warning_observation_mask(image.size,self.panel)
        anchor=tuple(round(v*s) for v,s in zip(self.anchor_fraction,image.size))
        view=map_view if map_managed or map_view is not None else self.navigator.locate(image,self.panel) if self.navigator else None
        self.current_view=view
        leader=self.leader.locate(image,view,captured if captured is not None else now) if view is not None else None
        if leader is not None:anchor=leader
        self.leader_verified=leader is not None
        geometry=(anchor,image.size)
        if self.route_geometry!=geometry:
            escape_route_samples(*geometry)
            self.route_geometry=geometry
        retained=None;warning_at=None
        if evidence is not None and view is not None and captured is not None:
            retained,warning_at=evidence(view,captured,image.size)
            if retained is not None:fast_warning=retained if fast_warning is None else cv2.bitwise_or(fast_warning,retained)
        raw=(raw_warning if raw_warning is not None else
             warning_regions(image,observed,view.background if view is not None else None,
                             view.walkable if view is not None else None,early=True))
        fast_confirmed=fast_warning is not None and fast_warning.shape==raw.shape and bool(fast_warning.any())
        if fast_confirmed:
            confirmed_warning=hidden_warning_extent(cv2.bitwise_and(fast_warning,observed),observed,self.panel)
            self.raw_warning=cv2.bitwise_or(raw,confirmed_warning)
            # A confirmed component cannot authorize a separate raw fragment.
            # Keep raw evidence for checking/return-area assessment, while the
            # threaded scanner alone owns the geometry allowed to drive escape.
            raw=confirmed_warning if map_managed else hidden_warning_extent(self.raw_warning,allowed,self.panel)
        else:self.raw_warning=raw
        # Occlusion can expose different pieces of the same warning on adjacent frames.
        ax,ay=anchor
        party=party_positions(image,observed,anchor,max_distance=520)
        if raw.any():
            distance=cv2.distanceTransform((raw==0).astype(np.uint8),cv2.DIST_L2,5)
            expanded=(distance<=90).astype(np.uint8)*255
            near=any(bool(expanded[max(0,y-35):min(image.height,y+36),max(0,x-35):min(image.width,x+36)].any())
                     for x,y in party+(anchor,))
            near=bool(near or distance[ay,ax]<=self.party_radius+90)
        else:expanded=np.zeros_like(raw);near=False
        fresh=self.previous_time is not None and .05<=now-self.previous_time<=1.25
        self.diagnostic=dict(map_aligned=view is not None,warning_area=int(np.count_nonzero(raw)),
            raw_warning_area=int(np.count_nonzero(self.raw_warning)),
            leader_coordinates_verified=self.leader_verified,leader_anchor=anchor,
            map_method=getattr(view,'method',None),
            near_party=near,temporal_fresh=fresh,fast_scan_confirmed=fast_confirmed,
            warning_observed_at=warning_at,retained_warning=retained is not None,
            frame_gap_seconds=round(now-self.previous_time,3) if self.previous_time is not None else None,
            party_visible=len(party))
        # A new large filled warning after a clean frame is already a temporal onset;
        # do not spend another capture interval waiting for it to turn solid.
        onset=near and fresh and self.previous_had_warning is False
        persistent=near and fresh and self.previous is not None and bool(cv2.bitwise_and(expanded,self.previous).any())
        self.previous=expanded if near else None
        self.previous_time=now
        self.previous_had_warning=near
        # In the threaded path, only the video scanner owns temporal confirmation.
        # Raw fallback and processed samples can arrive at different speeds; two
        # reads of the same raw image must never count as two independent flashes.
        confirmed=(persistent or onset or (fast_confirmed and near))
        if confirmed and (not map_managed or fast_confirmed):
            self.confirmed_at=now
            self.last_danger=expanded.copy()
            self.clear_since=None
            if self.navigator and view is None:
                return DodgePlan('blocked',expanded,anchor,reason='Warning confirmed; map position could not be verified.',party=party)
            ground=view.walkable if view is not None else None
            clickable=(None if self.joystick and view is not None else visible_map_ground(image,view.background,allowed)
                       if view is not None and view.background is not None
                       else plausible_ground(image,allowed))
            preferred=None
            if view is not None and self.escape_world is not None:
                inverse=cv2.invertAffineTransform(view.screen_to_map)
                preferred=tuple(inverse@np.append(self.escape_world,1))
            routes=prepare_escape_routes(view.walkable,anchor,image.size) if view is not None else None
            target,whole_party_clear=choose_destination(image,allowed,expanded,anchor,party,self.party_radius,ground,clickable,preferred,routes)
            if target is not None and view is not None:
                self.escape_world=view.screen_to_map@np.array([*target,1])
            self.diagnostic['escape_world']=self.escape_world.tolist() if self.escape_world is not None else None
            self.diagnostic['escape_target_changed']=bool(preferred is not None and target is not None and math.dist(preferred,target)>12)
            return DodgePlan('candidate' if target else 'blocked',expanded,anchor,target,
                             ('Projected party clearance; verifying after movement.' if whole_party_clear
                              else 'Moving farther out; followers still need rechecking.') if target
                             else ('Warning confirmed; no straight walkable escape route found.' if view is not None
                                   else 'Warning confirmed, but no clear ground route is visible.'),party,whole_party_clear,ground,clickable,
                             view.screen_to_map if view is not None else None,
                             automatic_target=target is not None)
        if not near and fast_confirmed and map_managed and self.raw_warning.any():
            distance=cv2.distanceTransform((self.raw_warning==0).astype(np.uint8),cv2.DIST_L2,5)
            near=bool(distance[ay,ax]<=self.party_radius+90 or
                      any(distance[py,px]<=125 for px,py in party))
        if near:
            return DodgePlan('checking',expanded,anchor,reason='Checking the warning on another frame.',party=party,
                             screen_to_map=view.screen_to_map if view is not None else None)
        # Keep a short hold through a warning's flashing/off phase; never plan from stale pixels.
        if self.confirmed_at is not None and now-self.confirmed_at<1.0:
            return DodgePlan('holding',self.last_danger,anchor,reason='Warning flicker; awaiting a fresh view.',party=party,
                             screen_to_map=view.screen_to_map if view is not None else None)
        # A brief unconfirmed flash must not erase the retreat heading. This
        # retains only a preference: fresh ground/route checks still precede
        # every input, and the position controller controls the warning hold.
        if self.confirmed_at is None or now-self.confirmed_at>=6:self.escape_world=None
        return DodgePlan('clear',np.zeros_like(raw),anchor,reason='No confirmed large warning near the character anchor.',party=party,
                         screen_to_map=view.screen_to_map if view is not None else None)


def draw_plan(image,plan,mode='Preview'):
    result=image.convert('RGB').copy()
    tint=Image.new('RGB',image.size,(255,80,90))
    mask=Image.fromarray((plan.danger>0).astype(np.uint8)*65)
    result.paste(tint,(0,0),mask)
    draw=ImageDraw.Draw(result)
    for px,py in plan.party:
        draw.ellipse((px-18,py-18,px+18,py+18),outline='#71d9ff',width=2)
    x,y=plan.anchor
    draw.ellipse((x-10,y-10,x+10,y+10),outline='cyan',width=3)
    if plan.destination:
        dx,dy=plan.destination
        draw.line((x,y,dx,dy),fill='#70ff9d',width=3)
        draw.ellipse((dx-15,dy-15,dx+15,dy+15),outline='#70ff9d',width=4)
    draw.rectangle((12,260,595,300),fill='#121923')
    suffix=' - NO MOVEMENT' if mode=='Preview' else ''
    draw.text((22,270),f'AVOIDANCE {mode.upper()}: {plan.state.upper()}{suffix}',fill='white')
    return result


class DodgeController:
    """Limit retries, reject stale plans, and never send input to excluded UI."""
    def __init__(self,panel):
        self.panel=panel
        self.last_move=-float('inf')
        self.attempts=0
        self.clear_frames=0
        self.purpose=None
        self.episode=None

    def points(self,image,plan,now,captured_at,continuation=False,episode=None):
        if plan.state=='clear':
            self.clear_frames+=1
            if self.clear_frames>=3: self.attempts=0
            return []
        self.clear_frames=0
        if plan.state!='candidate' or not plan.destination or now-captured_at>.9:
            return []
        # Positioning owns the retreat lifecycle. Fresh detector frames and
        # projected copies keep this token; only a new positioning episode
        # may rearm an exhausted same-purpose budget without clear frames.
        if self.purpose!=plan.purpose or self.episode!=episode:
            self.attempts=0;self.purpose=plan.purpose;self.episode=episode
            self.last_move=-float('inf')
        if not continuation and (now-self.last_move<.45 or self.attempts>=8):
            return []
        x,y=plan.destination
        if plan.purpose=='gather':
            # A joystick-only action. The dispatcher must independently verify
            # the control, edge, direction and terrain with escape_gesture.
            if (not plan.leader_verified or plan.gather_direction is None or plan.mapped_ground is None or
                    not (0<=x<image.width and 0<=y<image.height) or plan.danger[y,x] or not plan.mapped_ground[y,x]):return []
            self.last_move=now
            if not continuation:self.attempts+=1
            return [(x,y)]
        allowed=world_mask(image.size,self.panel)
        if not (0<=x<image.width and 0<=y<image.height) or not allowed[y,x] or plan.danger[y,x]:
            return []
        if plan.clickable_ground is not None and not plan.clickable_ground[y,x]: return []
        # Recheck terrain locally even if the caller hands us a modified plan.
        if plan.mapped_ground is not None:
            # Validate the selected point against the current plan's terrain,
            # including caller modifications; a cached clearance is not trusted.
            if (x<11 or y<11 or x+11>=image.width or y+11>=image.height or
                    not plan.mapped_ground[y-11:y+12,x-11:x+12].all()):return []
        elif not plausible_ground(image,allowed)[y,x]: return []
        self.last_move=now
        if not continuation:self.attempts+=1
        # The first ground click can be ignored during Auto; the second requests movement.
        return [(x,y),(x,y)]
