"""Recognize the DG Goal controls and use health bars only to request skull checks."""
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image
from .config import assets
from .vision import TemplateLocator


@lru_cache(maxsize=8)
def template(name):
    return Image.open(assets()/'combat'/f'{name}.png').convert('RGB')


@lru_cache(maxsize=32)
def control_locator(panel,kind):
    if kind=='leave':return TemplateLocator(template(kind),(0,0,.16,.12),.86)
    if kind=='collapse':
        _,top,right,_=panel
        box=(max(0,right-.09),max(0,top-.08),min(1,right+.04),top+.025)
    else:box=(0,.48,.18,.73)
    return TemplateLocator(template(kind),box,.88)


def control(image,panel,kind):
    return control_locator(tuple(panel),kind).locate(image)


def dungeon_visible(image):
    return control_locator((),'leave').locate(image) is not None


def boss_bar(image):
    """Recognize the boss HUD's frame, percentage glyph and health-bar borders.

    Red fill is deliberately not evidence: pets have real red health bars too,
    and an almost defeated boss may have fewer than 24 red pixels remaining.
    Images from the capture path are normalized to 780 pixels wide.
    """
    if image.width==780 and image.mode=='RGB':
        w,h=image.size
        # All reads end within 80 rows of a crest found above .115*h.
        # Retain absolute coordinates while avoiding a full capture copy.
        rgb=np.asarray(image.crop((0,0,w,min(h,round(h*.115)+80))))
    else:
        # Preserve conversion before resizing for non-normalized inputs.
        image=image.convert('RGB')
        if image.width!=780:
            image=image.resize((780,round(image.height*780/image.width)))
        w,h=image.size
        rgb=np.asarray(image)
    top=round(h*.075)
    def crest_mask(pixels):
        r,g,b=np.asarray(pixels,dtype=np.int16).transpose(2,0,1)
        return ((r>110)&(g>80)&(r-g<100)&(g-b>45)).astype(np.uint8)*255
    frame=crest_mask(template('boss-frame'))
    search=rgb[top:round(h*.115),20:120]
    scores=cv2.matchTemplate(crest_mask(search),frame,cv2.TM_CCOEFF_NORMED)
    _,score,_,(_,y)=cv2.minMaxLoc(scores)
    if score<.82:
        # Yellow ship planks also pass the gold colour mask and obscure the
        # crest's silhouette. Its dark engraved edges still distinguish it.
        def edges(pixels):
            gray=cv2.cvtColor(np.asarray(pixels),cv2.COLOR_RGB2GRAY)
            return cv2.dilate(cv2.Canny(gray,50,100),np.ones((3,3),np.uint8))
        outlines=cv2.matchTemplate(edges(search),edges(template('boss-frame')),cv2.TM_CCOEFF_NORMED)
        outlines[scores<.55]=-1
        _,score,_,(_,y)=cv2.minMaxLoc(outlines)
        if score<.74:
            # A gold deck can merge with the dragon crest. Require a second
            # independent HUD feature before accepting its weaker outline:
            # the pointed right end of the bar at the same vertical alignment.
            # Percentage and both long borders are still required below.
            if score<.55:return False
            crest_y=top+y
            end=rgb[crest_y+35:crest_y+80,503:543]
            dark_end=(end.max(axis=2)<75).astype(np.uint8)*255
            shape=(np.asarray(template('boss-bar-end')).max(axis=2)<75).astype(np.uint8)*255
            if cv2.minMaxLoc(cv2.matchTemplate(dark_end,shape,cv2.TM_CCOEFF_NORMED))[1]<.88:
                # An empty health bar is dark inside on lava backgrounds; the
                # binary mask then merges its interior with the outline. Match
                # the pointed outline itself, with the independent crest,
                # percentage and both long bar borders still required.
                edge_score=cv2.minMaxLoc(cv2.matchTemplate(edges(end),edges(template('boss-bar-end')),cv2.TM_CCOEFF_NORMED))[1]
                if edge_score<.80:return False
    # Align to the fixed dragon crest; names, portraits and HP digits vary.
    crest_y=top+y
    area=rgb[crest_y+45:crest_y+75,265:325]
    white=(area.min(axis=2)>125).astype(np.uint8)*255
    glyph=(np.asarray(template('boss-percent')).min(axis=2)>125).astype(np.uint8)*255
    if cv2.minMaxLoc(cv2.matchTemplate(white,glyph,cv2.TM_CCOEFF_NORMED))[1]<.73:return False
    dark=rgb[crest_y+43:crest_y+78,115:505].max(axis=2)<75
    lines=dark.mean(axis=1)>.82
    # Top and bottom outlines enclose the percentage, even at very low HP.
    return bool(lines[:9].any() and lines[25:].any())


class PanelPolicy:
    def __init__(self):
        self.hidden=False
        self.changed_at=-float('inf')
        self.absent_since=None
        self.present_frames=0
        self.boss_seen=False
        self.boss_absent_since=None
        self.reopen_after=-float('inf')
        self.inspection_quiet_since=None
        self.inspection_checked_at=None

    def begin_encounter(self):
        self.boss_seen=False
        self.boss_absent_since=None
        self.absent_since=None
        self.present_frames=0
        self.reopen_after=-float('inf')
        self.inspection_quiet_since=None
        self.inspection_checked_at=None

    def stale_retreat_inspection(self,now,warning,fresh):
        """Permit only a skull check, never movement or an assumed defeat.

        A remembered escape can stay blocked when its old ground is offscreen.
        It must not veto inspection forever after the boss HUD disappears.
        Actual warning evidence, stale video and recent input reset quiet time.
        """
        if self.inspection_checked_at is not None and now-self.inspection_checked_at>1:
            self.inspection_quiet_since=None
        self.inspection_checked_at=now
        if (not fresh or warning or not self.boss_seen or self.boss_absent_since is None
                or now<self.reopen_after):
            self.inspection_quiet_since=None
            return False
        if self.inspection_quiet_since is None:self.inspection_quiet_since=now
        return now-self.boss_absent_since>=6 and now-self.inspection_quiet_since>=3

    def dodge_input(self,now):
        """Each successfully sent movement input renews the three-second grace."""
        self.reopen_after=max(self.reopen_after,now+3.)

    def update(self,enemies,now,boss=None,framed_enemies=False):
        if boss is not None:
            self.boss_seen=self.boss_seen or bool(boss)
            if boss:self.boss_absent_since=None
            elif self.boss_absent_since is None:self.boss_absent_since=now
            if self.hidden and now<self.reopen_after:
                self.absent_since=None
                self.present_frames=0
                return None
            # Red resources, equipment and scenery can resemble small enemy
            # bars. Once the top boss bar was seen, its sustained disappearance
            # must allow a skull inspection even if those red objects remain.
            # Opening the list never establishes defeat; the runner still needs
            # two independent skull checks before advancing.
            if self.boss_seen:enemies=bool(boss)
            # A missed/occluded top bar cannot trap a finished encounter behind
            # the list forever. With no observed boss, allow a slower inspection
            # despite ambiguous red objects; only skulls can advance the run.
            if (self.hidden and not boss and not (framed_enemies and enemies and not self.boss_seen) and self.boss_absent_since is not None and
                    now-self.boss_absent_since >= (1.5 if self.boss_seen else 6.)):
                return 'expand'
        if enemies:
            self.absent_since=None;self.present_frames+=1
        else:
            self.present_frames=0
            if self.absent_since is None:self.absent_since=now
        if self.hidden:
            if self.absent_since is not None and now-self.absent_since>=1.5:
                return 'expand'
        elif self.present_frames>=2 and now-self.changed_at>=2:
            return 'collapse'
        return None

    def changed(self,hidden,now):
        self.hidden=hidden;self.changed_at=now
        self.absent_since=None;self.present_frames=0
        # Panel toggles are not encounter boundaries. Keep boss evidence until
        # the next verified Go click, including a temporary mid-fight inspection.

    def diagnostic(self,now):
        return dict(hidden=self.hidden,boss_seen=self.boss_seen,
                    dodge_grace_seconds=round(max(0,self.reopen_after-now),2),
                    boss_absent_seconds=round(now-self.boss_absent_since,2) if self.boss_absent_since is not None else None)
