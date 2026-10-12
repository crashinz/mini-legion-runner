from __future__ import annotations

import threading
import time
import random
import math
from dataclasses import dataclass
from PIL import Image

from .config import data_dir, template_path, resolve_template
from .vision import normalized, matches, first_target, pixel_box, TemplateLocator
from .avoidance import AvoidanceObserver, DodgeController, DodgePlan, draw_plan
from .navigation import navigator_for_config
from .movement import MovementVerifier
from .joystick import escape_gesture
from .positions import PositionController, boss_positions
from .warning_scan import FastWarningScanner, ScanFrame, MapTracker
from .combat_panel import PanelPolicy, control as panel_control, dungeon_visible, boss_bar
from .health import read_health


class Stopped(Exception):
    pass


class TimedStop(Stopped):
    pass


class RunError(RuntimeError):
    pass


class EncounterChanged(RunError):
    pass


class SetupError(RunError):
    """A changed coordinate system needs calibration, not recognition retries."""
    pass


@dataclass(frozen=True)
class ApproachCombat:
    """A boss HUD interrupted this approach; it does not identify that boss."""
    index: int


class PauseEvent(threading.Event):
    """Keep every pause request visible even when resumed between control checks."""
    def __init__(self):
        super().__init__()
        self._generation=0
        self._generation_lock=threading.Lock()

    @property
    def generation(self):
        with self._generation_lock:return self._generation

    def set(self):
        with self._generation_lock:
            self._generation+=1
            super().set()


class Control:
    def __init__(self):
        self.stop = threading.Event()
        self.paused = PauseEvent()
        self.preview = threading.Event()
        self.paused_seconds = 0.
        self.session = None

    @property
    def finish_requested(self):
        return bool(self.session and self.session.finish_due)

    def check_boundary(self):
        self.check()
        if self.finish_requested:
            raise TimedStop('Time limit reached. Current activity finished; no new repeat started.')

    def check_deadline(self):
        if self.session and self.session.immediate_due:
            raise TimedStop('Time limit reached. Stopped; an Android command already sent may finish.')

    def check(self):
        start=time.monotonic()
        paused=self.paused.is_set()
        if self.session:self.session.pause(paused)
        try:
            self.check_deadline()
            while self.paused.is_set() and not self.stop.is_set():
                self.stop.wait(.1);self.check_deadline()
        finally:
            if paused:self.paused_seconds += time.monotonic()-start
            if self.session and not self.paused.is_set():self.session.pause(False)
        if self.stop.is_set():
            raise Stopped()

    def active_time(self):
        return time.monotonic()-self.paused_seconds

    def wait(self, seconds):
        remaining = float(seconds)
        while remaining > 0:
            self.check()
            start = time.monotonic()
            self.stop.wait(min(.1, remaining))
            if not self.paused.is_set():
                remaining -= time.monotonic() - start
        self.check()


class Runner:
    def __init__(self, adb, config, control, emit=lambda *args: None):
        import cv2
        import sys
        # Three concurrent vision workers must not each flood the CPU thread pool.
        cv2.setNumThreads(2)
        # Short native vision calls repeatedly release/reacquire the GIL. A
        # competing Python worker must not hold every return for the default
        # 5ms timeslice during a brief warning flash.
        sys.setswitchinterval(min(sys.getswitchinterval(), .001))
        self.adb, self.cfg, self.control, self.emit = adb, config, control, emit
        self.go = Image.open(template_path("go")).convert("RGB")
        self.skull = Image.open(template_path("skull")).convert("RGB")
        self.native_size = None
        self.last_image = None
        self.portraits = [Image.open(resolve_template(row['template'])).convert('RGB') for row in config.get('roster', [])]
        self.skull_order = config.get('selection_mode') == 'skull_order'
        self.in_combat=False
        self.capture_started=0.
        self.avoidance_mode=config.get('avoidance_mode','Off')
        self.avoidance=AvoidanceObserver(config['panel'],config.get('avoidance_anchor',[.5,.53]),
                                        config.get('avoidance_party_radius',140),navigator_for_config(config),
                                        joystick=config.get('avoidance_input','Joystick drag')=='Joystick drag')
        self.dodging=DodgeController(config['panel'])
        self.last_avoidance_log=0.
        self.last_stale_warning_log=0.
        self.live_capture=None
        self.held_joystick=None
        from .steering import RetreatScenery
        self.retreat_scenery=RetreatScenery()
        self.capture_status=None
        self.warning_scanner=None
        self.map_tracker=None
        self.fast_warning_mask=None
        self.fast_map_view=None
        self.fast_raw_warning=None
        self.warning_observed_at=None
        self.combat_checked_image=None
        self.go_at=None
        self.last_video_frame=0.
        self.last_scan_frame=0.
        self.diagnostics=None
        self.warning_counts={}
        self.exact_map_refresh_hits={'preplanning':0,'dispatch':0}
        self.warning_taps=0
        self.warning_drags=0
        self.last_input_kind=None
        self.last_input_started=None
        self.last_input_ended=None
        self.last_diagnostic_log=0.
        self.movement=MovementVerifier()
        self.last_movement_result=None
        self.positioning=None
        self.positioning_index=None
        self.positioning_engaged=False
        self.go_capture=None
        self.approach_combat_index=None
        self.approach_quiet_since=None
        self.approach_quiet_observed_at=None
        self.panel_policy=PanelPolicy()
        self.panel_toggle_sent_at=-float('inf')
        self.last_preview_at=0.
        self.guard_locators={}

    def show_plan(self,image,plan):
        # Rendering hidden previews competes with the warning scanner for CPU.
        now=time.monotonic()
        if self.control.preview.is_set() and now-self.last_preview_at>=.2:
            self.last_preview_at=now
            self.emit('image',draw_plan(image,plan,self.avoidance_mode))

    def set_panel_hidden(self,hidden):
        if self.panel_policy.hidden==hidden:return
        self.panel_policy.changed(hidden,time.monotonic())
        panel=None if hidden else self.cfg['panel']
        self.avoidance.panel=panel
        self.dodging.panel=panel
        if self.positioning is not None:self.positioning.panel=panel
        self.avoidance.reset()
        self.fast_warning_mask=None
        self.fast_map_view=None
        self.fast_raw_warning=None
        if self.map_tracker:self.map_tracker.set_panel(panel)
        if self.warning_scanner:self.warning_scanner.set_panel(panel)

    def toggle_boss_panel(self,image,kind,deferred=False):
        if deferred and time.monotonic()-self.panel_toggle_sent_at<1.:return False
        if not dungeon_visible(image):return False
        hit=panel_control(image,self.cfg['panel'],kind)
        if hit is None:return False
        self.control.check()
        if time.monotonic()-self.capture_started>.9:return False
        self.tap(hit.x,hit.y)
        if deferred:
            # Combat keeps scanning instead of waiting for a PNG screenshot.
            # ensure_combat_screen verifies the changed icon on a later frame.
            self.panel_toggle_sent_at=time.monotonic()
            self.log('DG Goal toggle requested; checking its control on the live feed.')
            return True
        self.control.wait(.25)
        combat=self.in_combat
        self.in_combat=False
        try:fresh=self.screen()
        finally:self.in_combat=combat
        opposite='expand' if kind=='collapse' else 'collapse'
        if panel_control(fresh,self.cfg['panel'],opposite) is None:
            raise RunError('DG Goal toggle is not verified yet. Rechecking its visible control.')
        self.set_panel_hidden(kind=='collapse')
        self.last_video_frame=time.monotonic()
        self.log('DG Goal hidden for combat.' if kind=='collapse' else 'DG Goal reopened to verify the skull.')
        return True

    def restore_boss_panel(self):
        image=self.screen()
        if dungeon_visible(image) and panel_control(image,self.cfg['panel'],'expand'):
            if not self.toggle_boss_panel(image,'expand'):
                raise RunError('Waiting for a fresh DG Goal expand control.')

    def ensure_combat_screen(self,image):
        dungeon=dungeon_visible(image)
        # Check the expected state first, using fresh pixels. When the collapse
        # icon is visible, searching the large area for an absent expand icon
        # adds latency to every warning response without establishing anything.
        expand=None
        if dungeon:
            expected='expand' if self.panel_policy.hidden else 'collapse'
            hit=panel_control(image,self.cfg['panel'],expected)
            if hit is not None:
                if expected=='expand':expand=hit
            else:
                other='collapse' if self.panel_policy.hidden else 'expand'
                hit=panel_control(image,self.cfg['panel'],other)
                if hit is not None:
                    self.set_panel_hidden(other=='expand')
                    if other=='expand':expand=hit
        if self.panel_policy.hidden:
            if not dungeon or expand is None:
                raise RunError('Combat screen or collapsed DG Goal control is covered; waiting.')
        elif not dungeon or hit is None:self.ensure_dungeon_screen(image)
        self.combat_checked_image=image

    def log(self, text):
        self.emit("log", text)

    def screen(self,raw=False):
        self.control.check()
        if getattr(self.live_capture,'joystick',False) is True and isinstance(getattr(self.live_capture,'error',None),str):
            raise RunError(self.live_capture.error+'; rebuilding the capture/control connection for this stage.')
        status=getattr(self.live_capture,'status',None)
        if isinstance(status,str) and status!=self.capture_status:
            self.log(status)
            self.capture_status=status
        self.capture_started=time.monotonic()
        capture=self.adb.screenshot
        if raw or self.in_combat and self.avoidance_mode!='Off':
            capture=getattr(self.adb,'screenshot_raw',capture)
        self.fast_warning_mask=None
        self.fast_map_view=None
        self.fast_raw_warning=None
        self.warning_observed_at=None
        self.combat_checked_image=None
        # Raw capture runs ahead of analysis. Consuming a raw frame must not mark
        # its still-pending warning analysis as already consumed.
        # Analysis can finish after the input freshness deadline. Preserve its
        # confirmed geometry long enough to register it onto newer pixels in
        # refresh_warning_frame; this does not authorize input on the old frame.
        sample=self.warning_scanner.sample(after=self.last_scan_frame,max_age=.65) if self.in_combat and self.warning_scanner else None
        if not isinstance(sample,ScanFrame):sample=None
        # Let the scanner finish a pending frame instead of competing with it by
        # re-analyzing raw video without its map. Keep stop/pause responsive and
        # fall back to screen checks if the worker has failed or stopped updating.
        if sample is None and self.in_combat and self.map_tracker is not None:
            deadline=time.monotonic()+.2
            while sample is None and time.monotonic()<deadline and not self.warning_scanner.error:
                published=getattr(self.warning_scanner,'published',None)
                if isinstance(published,threading.Event):
                    self.control.check()
                    published.wait(.02)
                    published.clear()
                    self.control.check()
                else:self.control.wait(.01)
                sample=self.warning_scanner.sample(after=self.last_scan_frame,max_age=.65)
        signal=self.warning_scanner.warning(after=self.last_video_frame) if self.in_combat and self.warning_scanner else None
        video=self.live_capture.latest(after=self.last_video_frame) if self.in_combat and self.live_capture else None
        if sample:
            image,self.capture_started=sample.native,sample.captured
            self.fast_warning_mask,self.fast_map_view=sample.mask,sample.view
            self.fast_raw_warning=sample.raw if sample.view is not None else None
            self.warning_observed_at=sample.warning_at
            self.last_scan_frame=self.capture_started
            self.last_video_frame=max(self.last_video_frame,self.capture_started)
        elif signal:
            image,self.capture_started,_,self.fast_warning_mask=signal
            self.last_video_frame=self.capture_started
        elif video:
            image,self.capture_started=video
            self.last_video_frame=self.capture_started
        else:
            image = capture()
        if self.native_size and image.size != self.native_size:
            raise SetupError("LDPlayer resolution changed. Recalibrate before continuing.")
        self.native_size = image.size
        expected = self.cfg.get("screen_ratio")
        if expected and abs(image.height / image.width - expected) > .025:
            raise SetupError("The screen shape changed. Recalibrate the boss panel.")
        self.last_image = sample.image if sample else signal[2] if signal else normalized(image)
        self.emit("image", self.last_image)
        return self.last_image

    def tap(self, x, y, validator=None):
        if self.held_joystick:self.held_joystick.release()
        self.control.check()
        if validator:
            while True:
                pause_generation=self.control.paused.generation
                point=validator(self.screen())
                if point is None: return False
                self.control.check()
                # A pause after recognition invalidates even a previously fresh
                # cost/target. Re-read it after resume before dispatching.
                if self.control.paused.generation==pause_generation:
                    x,y=point;break
        else:self.control.check()
        factor = self.native_size[0] / 780
        self.adb.tap(x * factor, y * factor)
        return True

    def recover(self, work):
        attempts = 0
        while True:
            self.control.check()
            try:
                result = work()
                if attempts:
                    self.log('Screen verified again; continuing the same stage.')
                return result
            except SetupError as exc:
                self.control.paused.set()
                self.emit('attention', str(exc) + ' Paused; correct the layout and press F8 to retry.')
                self.control.check()
            except RunError as exc:
                attempts += 1
                self.emit('stage','Rechecking the game screen')
                if self.last_image and (attempts == 1 or attempts % 10 == 0):
                    self.last_image.save(data_dir()/'last-issue.png')
                delay = min(5., 1. + attempts*.5)
                self.log(f'{exc} Automatic retry {attempts} in {delay:g}s; waiting for a verified screen. F8 pauses; F9 stops.')
                self.control.wait(delay)

    def scroll(self, down, distance=.25):
        if self.held_joystick:self.held_joystick.release()
        self.control.check()
        self.ensure_dungeon_screen(self.screen())
        left, top, right, bottom = pixel_box(self.cfg["panel"], self.last_image)
        x = left + (right-left) * .40
        y1, y2 = top + (bottom-top)*.75, top + (bottom-top)*(.75-distance)
        if not down:
            y1, y2 = y2, y1
        factor = self.native_size[0] / 780
        self.control.check()
        self.adb.swipe(x*factor, y1*factor, x*factor, y2*factor, 650)
        self.control.wait(.8)

    def panel_same(self, first, second):
        import numpy as np
        box = pixel_box(self.cfg["panel"], first)
        a, b = np.array(first.crop(box), dtype=float), np.array(second.crop(box), dtype=float)
        return abs(a-b).mean() < 2.5

    def visible(self, image, only=None):
        result = {}
        left,top,right,bottom=self.cfg['panel']
        portrait_box=(left,top,left+(right-left)*.25,bottom)
        for index, portrait in enumerate(self.portraits):
            if only is not None and index != only: continue
            hits = matches(image, portrait, portrait_box, self.cfg['portrait_threshold'], scales=(1,))
            if len(hits) > 1:
                raise RunError(f"Boss {index+1}'s portrait matches multiple rows. Teach a more distinctive crop.")
            if hits:
                result[index] = hits[0]
        return result

    def ensure_dungeon_screen(self,image):
        if self.cfg.get('dungeon_template'):
            locator=self.guard_locator('dungeon_template','dungeon_box')
            if locator.locate(image) is None:
                raise RunError('The selected dungeon name is not visible. Close menus or choose the correct profile.')
        if self.cfg.get('panel_header_template'):
            locator=self.guard_locator('panel_header_template','panel_header_box')
            template=locator.template
            if locator.locate(image) is None:
                # Recruitment text may cross the title while the list remains usable.
                # A weaker title requires two independently recognized status rows.
                title=matches(image,template,self.cfg['panel_header_box'],.70)
                statuses=matches(image,self.go,self.cfg['panel'],self.cfg['threshold'])
                statuses+=matches(image,self.skull,self.cfg['panel'],self.cfg['threshold'])
                left,top,right,bottom=pixel_box(self.cfg['panel'],image)
                rows=[]
                for marker in statuses:
                    if marker.x>left+.75*(right-left) and all(abs(marker.y-y)>30 for y in rows):
                        rows.append(marker.y)
                # The title's transparent background follows the map. A dark
                # floor can lower whole-crop brightness despite unchanged white
                # lettering. This is panel evidence only: independently bright
                # status rows and bright title ink are still required.
                if not title and len(rows)>=2:
                    title=self.readable_panel_title(image,template)
                if not title or len(rows)<2:
                    raise RunError('DG Goal could not be verified. Close menus and expand the list, then retry.')

    def readable_panel_title(self,image,template):
        import cv2
        import numpy as np
        source=np.asarray(image.crop(pixel_box(self.cfg['panel_header_box'],image)).convert('RGB'))
        for scale in (.9,1,1.1):
            width,height=round(template.width*scale),round(template.height*scale)
            if width>source.shape[1] or height>source.shape[0]:continue
            target=np.asarray(template.resize((width,height)).convert('RGB'))
            ink=target.min(axis=2)>180
            if ink.sum()<10:continue
            _,score,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(source,target,cv2.TM_CCOEFF_NORMED))
            if score<self.cfg['threshold']:continue
            brightness=source[y:y+height,x:x+width][ink].mean()/target[ink].mean()
            if .70<=brightness<=1.8:return True
        return False

    def guard_locator(self,template_key,box_key):
        key=(self.cfg[template_key],tuple(self.cfg[box_key]),self.cfg['threshold'])
        if key not in self.guard_locators:
            self.guard_locators[key]=TemplateLocator(Image.open(resolve_template(key[0])).convert('RGB'),
                                                     key[1],key[2],(.9,1,1.1))
        return self.guard_locators[key]

    def rewind(self):
        current = self.screen()
        for _ in range(self.cfg["scroll_limit"]):
            if 0 in self.visible(current):
                return current
            self.scroll(False)
            current = self.screen()
        raise RunError("Could not find the taught first boss. Check DG Goal and your portrait crops.")

    def row_status(self, image, index, portrait):
        expected_y = portrait.y + self.cfg['roster'][index]['status_dy']
        go = matches(image, self.go, self.cfg['panel'], self.cfg['threshold'])
        skull = matches(image, self.skull, self.cfg['panel'], self.cfg['threshold'])
        nearby = [(kind, h) for kind, hits in [('go', go), ('skull', skull)] for h in hits
                  if abs(h.y-expected_y) < 18 and h.x > portrait.x + 30]
        if len(nearby) != 1:
            return None, None
        return nearby[0]

    def status_rows(self, image):
        """Use a common row center: the tight Go sample sits above the skull sample."""
        left,top,right,bottom=self.cfg['panel']
        box=(left+(right-left)*.75,top,right,bottom)
        rows=[(kind,hit,hit.y+(6.5 if kind=='go' else 0))
              for kind,template in [('go',self.go),('skull',self.skull)]
              for hit in matches(image,template,box,self.cfg['threshold'])]
        rows.sort(key=lambda row:row[2])
        if any(b[2]-a[2]<35 for a,b in zip(rows,rows[1:])):
            raise RunError('Overlapping Go/skull detections. Recheck the DG Goal list.')
        return rows

    def begin_ordered_list(self):
        """Return to the top before counting, including when starting mid-dungeon."""
        self.restore_boss_panel()
        self.log('Returning DG Goal to the top before counting bosses.')
        self.portraits=[]
        self.cfg['roster']=[]
        stable=0
        for attempt in range(max(self.cfg['scroll_limit'],self.cfg['bosses']*2+3)):
            before=self.screen(); self.ensure_dungeon_screen(before)
            # A longer final drag distinguishes the edge from an occasional sticky drag.
            self.scroll(False, distance=.40 if stable>=2 else .25)
            after=self.screen(); self.ensure_dungeon_screen(after)
            left,top,right,bottom=pixel_box(self.cfg['panel'],after)
            stable=stable+1 if self.rows_stationary(before,after) else 0
            if stable>=3:
                rows=self.status_rows(after)
                if rows and 20<=rows[0][2]-top<=50:
                    self.remember_row(after,rows[0][2])
                    self.log('Top confirmed; following boss rows downward.')
                    return
            if attempt and attempt%6==0:
                self.log('Still locating the top of DG Goal.')
        raise RunError('Could not confirm the top of DG Goal. Expand the list and retry.')

    def rows_stationary(self,before,after):
        """Compare face patches at the same coordinates, ignoring marquee names/world."""
        left,top,right,bottom=pixel_box(self.cfg['panel'],before)
        rows=self.status_rows(before)
        checked=0
        for kind,hit,center in rows:
            if center-20<top or center>bottom-18:
                continue
            box=(left+30,round(center-20),left+55,round(center-1))
            patch=before.crop(box)
            region=((box[0]-2)/before.width,(box[1]-2)/before.height,
                    (box[2]+2)/before.width,(box[3]+2)/before.height)
            found=matches(after,patch,region,.94,scales=(1,))
            if not found or abs(found[0].y-(box[1]+box[3])/2)>1:
                return False
            checked+=1
        return checked>=min(2,self.cfg['bosses'])

    def remember_row(self,image,center):
        left,top,right,bottom=pixel_box(self.cfg['panel'],image)
        if center-20<top or center>bottom-18:
            raise RunError('The next boss row is clipped. Scroll it fully into view.')
        # Temporary visual anchor, sampled automatically; no catalog portrait required.
        box=(left+30,round(center-20),left+55,round(center-1))
        portrait=image.crop(box).convert('RGB')
        import numpy as np
        if np.array(portrait).std()<8:
            raise RunError('The boss row is obscured. Waiting for a clear DG Goal list.')
        self.portraits.append(portrait)
        self.cfg['roster'].append({'name':f'Boss {len(self.portraits)}','status_dy':10.5})

    def seek_ordered(self,index):
        if index<len(self.portraits):
            return self.seek(index)
        if index!=len(self.portraits) or not index:
            raise RunError('Boss order needs to be initialized from the top.')
        for attempt in range(self.cfg['scroll_limit']*4):
            image=self.screen(); self.ensure_dungeon_screen(image)
            seen=self.visible(image)
            previous=seen.get(index-1)
            if previous:
                kind,hit=self.row_status(image,index-1,previous)
                if kind!='skull':
                    raise RunError('The preceding boss has no confirmed skull yet.')
                rows=self.status_rows(image)
                following=[row for row in rows if 45<=row[2]-hit.y<=70]
                _,top,_,bottom=pixel_box(self.cfg['panel'],image)
                if len(following)==1 and following[0][2]<=bottom-18:
                    self.control.wait(.6)
                    fresh=self.screen(); self.ensure_dungeon_screen(fresh)
                    seen2=self.visible(fresh)
                    if index-1 in seen2:
                        kind2,hit2=self.row_status(fresh,index-1,seen2[index-1])
                        rows2=self.status_rows(fresh)
                        next2=[r for r in rows2 if kind2=='skull' and 45<=r[2]-hit2.y<=70]
                        if len(next2)==1 and next2[0][0]==following[0][0] and abs(next2[0][2]-following[0][2])<4:
                            self.remember_row(fresh,next2[0][2])
                            return self.seek(index)
                self.scroll(True)
            else:
                # A drag may jump over the boundary: recover the previous row first.
                self.log('Rechecking the previous skull after scrolling.')
                rows=self.status_rows(image)
                if len(rows)>=2 and all(kind=='go' for kind,_,_ in rows):
                    # Earlier rows were completed in order. An entirely living
                    # page is below that boundary; a blind downward sweep would
                    # move farther away. This is only a scroll direction hint,
                    # never identity or defeat proof.
                    self.scroll(False)
                    continue
                self.seek(index-1)
        raise RunError('Could not find the row directly below the previous skull after four search passes.')

    def seek(self, index):
        image = self.screen()
        self.ensure_dungeon_screen(image)
        # Alternate bounded sweeps; finicky drags can miss a row without ending a run.
        previous_visible = {}
        overlap_lost = False
        for page in range(self.cfg["scroll_limit"] * 4):
            self.ensure_dungeon_screen(image)
            if page and page % 6 == 0:
                self.log(f'Boss {index+1}: still searching up/down, drag {page}.')
            before = self.visible(image)
            edge_direction=None
            if index in before and not overlap_lost:
                kind, hit = self.row_status(image, index, before[index])
                _,top,_,bottom=pixel_box(self.cfg['panel'],image)
                if kind and hit.y > bottom-18:
                    edge_direction=True
                    kind=None
                elif kind and hit.y < top+14:
                    edge_direction=False
                    kind=None
                if kind:
                    self.control.wait(.6)
                    fresh = self.screen()
                    visible = self.visible(fresh)
                    if index in visible:
                        kind2, hit2 = self.row_status(fresh, index, visible[index])
                        if kind2 == kind and abs(hit2.y-hit.y) < 4:
                            return kind, hit2
                    self.log("Row is moving; waiting and searching again.")
                    self.control.wait(.8)
            down = (page // self.cfg['scroll_limit']) % 2 == 0
            # Prefer the direction indicated by known neighbors.
            if before:
                if index < min(before):
                    down = False
                elif index > max(before):
                    down = True
            if edge_direction is not None:
                down=edge_direction
            self.scroll(down)
            next_image = self.screen()
            after = self.visible(next_image)
            overlap_lost = bool(before and after and not set(before).intersection(after))
            if overlap_lost:
                self.log("Scroll jumped past the overlapping rows; searching back for the expected portrait.")
            image = next_image
        raise RunError(f"Could not verify boss {index+1} after four search passes. Check its taught portrait or list position.")

    def wait_for_boss(self, index, hit):
        if getattr(self,'defeat_pending',False):
            self.resume_after_defeat(index)
        if (self.avoidance_mode=='Dodge' and self.go_at is not None and
                (self.positioning is None or self.positioning_index!=index)):
            # Finish this Go's panel transition before starting warning workers.
            # A later warning must not leave the expanded list covering the
            # battlefield indefinitely. Retrying this stage never repeats Go.
            image=self.screen()
            self.check_defeat(image,index)
            self.ensure_combat_screen(image)
            if not self.panel_policy.hidden and not self.toggle_boss_panel(image,'collapse'):
                raise RunError('Waiting for a fresh DG Goal collapse control before combat monitoring.')
        if self.avoidance_mode in ('Preview','Dodge'):
            from .diagnostics import FightDiagnostics
            self.diagnostics=FightDiagnostics(data_dir()/'avoidance-debug',index+1)
            self.warning_counts={}
            self.exact_map_refresh_hits={'preplanning':0,'dispatch':0}
            self.warning_taps=0
            self.warning_drags=0
            self.last_diagnostic_log=0.
            self.in_combat=True
            self.avoidance.reset()
            new_positions=self.positioning is None or self.positioning_index!=index
            if new_positions:
                self.positioning_engaged=False
                self.positioning=PositionController(self.cfg['panel'],self.avoidance.navigator,boss_positions(self.cfg,index),self.cfg.get('avoidance_party_radius',140))
                self.positioning.gather_enabled=self.cfg.get('avoidance_input','Joystick drag')=='Joystick drag'
                self.positioning_index=index
            self.positioning.panel=None if self.panel_policy.hidden else self.cfg['panel']
            self.dodging=DodgeController(self.cfg['panel'])
            self.dodging.panel=self.positioning.panel
            self.movement=MovementVerifier()
            self.last_movement_result=None
            if self.avoidance.navigator is not None and hasattr(self.avoidance.navigator,'reset'):
                self.avoidance.navigator.reset()
            if new_positions and self.go_capture and self.avoidance.navigator is not None:
                snapshot,captured=self.go_capture
                view=self.avoidance.navigator.locate(snapshot,self.cfg['panel'])
                if view is not None:
                    anchor=tuple(round(v*s) for v,s in zip(self.cfg.get('avoidance_anchor',[.5,.53]),snapshot.size))
                    self.positioning.trail.observe(view,anchor,captured)
            try:
                if hasattr(self.adb,'start_capture'):
                    factory=getattr(self.adb,'start_combat_capture',self.adb.start_capture)
                    self.live_capture=factory(self.native_size)
                    if getattr(self.live_capture,'joystick',False) is True:
                        from .held_joystick import HeldJoystick
                        self.held_joystick=HeldJoystick(self.live_capture,self.control)
                    self.last_video_frame=0.
                    self.last_scan_frame=0.
                    self.warning_scanner=FastWarningScanner(self.live_capture,self.positioning.panel,self.go_at,
                                                           self.cfg.get('avoidance_anchor',[.5,.53]))
                    if self.avoidance.navigator is not None:
                        self.map_tracker=MapTracker(self.live_capture,self.avoidance.navigator,self.warning_scanner,self.positioning.panel)
                    self.log("Fast warning scanner active; watching flashes between movement checks.")
                return self.wait_with_avoidance(index)
            finally:
                self.in_combat=False
                if self.held_joystick:
                    self.held_joystick.close()
                    self.held_joystick=None
                if self.map_tracker:
                    self.map_tracker.close()
                    self.log(f'Background map tracking: {self.map_tracker.stats()}')
                    self.map_tracker=None
                if self.warning_scanner:
                    self.warning_scanner.close()
                    for event in self.warning_scanner.events():self.log(event)
                    self.log(f"Fast warning scan: {self.warning_scanner.stats()}")
                    self.warning_scanner=None
                self.fast_warning_mask=None
                if self.live_capture:
                    self.live_capture.close()
                    self.live_capture=None
                self.diagnostics.close()
                if self.diagnostics.error:
                    self.log(f'Local avoidance snapshots unavailable: {self.diagnostics.error}')
                self.diagnostics=None
                if self.movement.pending is not None:
                    self.log('Fight ended before movement could be verified; damage avoidance is unverified.')
                self.log(f'Boss {index+1} avoidance summary: {self.warning_counts}; ground taps sent={self.warning_taps}; joystick drags sent={self.warning_drags}.')
        low, high = self.cfg["waits"][index]
        seconds = random.uniform(low, high)
        timed = self.cfg["mode"] == "Per-boss timers"
        observed_combat=getattr(self,'approach_combat_index',None)==index
        minimum_until=None
        if timed:
            self.log(f"Boss {index+1}: random wait {seconds:.1f}s ({low:g}–{high:g}s), then checking its skull.")
            if observed_combat:
                # Check an unidentified fight during the timing floor too;
                # its disappearance may require selecting our actual target.
                minimum_until=self.control.active_time()+seconds
                budget=seconds+8
            else:
                self.control.wait(seconds)
                budget = 8
        else:
            self.log(f"Boss {index+1}: watching for its skull (limit {self.cfg['max_wait']} seconds).")
            budget = self.cfg["max_wait"]
        elapsed, consecutive, missing = 0., 0, 0
        while elapsed < budget:
            started=self.control.active_time()
            image = self.screen()
            self.check_defeat(image,index)
            if getattr(self,'approach_combat_index',None)==index:
                self.ensure_combat_screen(image)
                if self.panel_policy.hidden:
                    self.restore_boss_panel()
                    if self.panel_policy.hidden:raise RunError('Waiting to verify the boss list before monitoring approach combat.')
                    continue
            visible = self.visible(image)
            missing=missing+1 if index not in visible else 0
            if missing >= 3:
                self.log(f'Boss {index+1}: portrait obscured or moved; searching the list again.')
                self.seek(index)
                image=self.last_image
                visible=self.visible(image)
                missing=0
            killed = index in visible and self.row_status(image, index, visible[index])[0] == 'skull'
            consecutive = consecutive + 1 if killed else 0
            if consecutive >= 2 and (minimum_until is None or self.control.active_time()>=minimum_until):
                self.log(f"Boss {index+1}: defeated (skull confirmed).")
                self.approach_combat_index=None
                return
            if getattr(self,'approach_combat_index',None)==index:
                self.retry_approach_combat(index,image,visible,quiet=not killed)
            self.control.wait(1.2)
            elapsed += max(1.2,self.control.active_time()-started)
        raise RunError(f"Boss {index+1}: no confirmed skull yet. Rechecking the same boss.")

    def refresh_map_provider(self,stage,*,record=True):
        """Reuse only an accepted pose for the refresh's chosen raw capture."""
        scanner=self.warning_scanner
        generation=getattr(scanner,'panel_generation',None)
        exact=getattr(scanner,'exact_view',None)
        if not isinstance(generation,int) or not callable(exact):return None
        def accepted(image,captured,panel):
            # Recognition can finish after raw selection's 250ms limit. It
            # must not renew that source clock or the 400ms dispatch deadline.
            if not 0<=time.monotonic()-captured<=.4:return None
            view=exact(image,captured,panel,generation)
            if view is not None and record:
                self.exact_map_refresh_hits[stage]+=1
                if stage=='preplanning':self.warning_refresh_exact_map=True
                else:self.avoidance.diagnostic['steering_refresh_exact_map']=True
            return view
        return accepted

    def refresh_escape_plan(self,image,plan):
        """Revalidate delayed planning against genuinely newer camera pixels.

        Return None to withhold input after a failed fresh-frame check. Source
        timestamps stay attached to their pixels; the 400ms input limit and
        independent release watchdog do not change.
        """
        self.avoidance.diagnostic['steering_refresh_exact_map']=False
        # Leave 80ms for final route/control checks inside the unchanged 400ms
        # dispatch limit. Refreshing an already usable 250ms frame repeats work
        # and can discard a route while the camera moves during that extra work.
        if not (self.avoidance_mode=='Dodge' and self.held_joystick and self.live_capture and
                plan.state=='candidate' and plan.purpose in ('escape','gather') and
                time.monotonic()-self.capture_started>.32):return image,plan
        video=self.live_capture.latest(after=self.capture_started,max_age=.25)
        if video is None:return image,plan
        native,captured=video
        if native.size!=self.native_size:
            self.held_joystick.release()
            raise SetupError('LDPlayer resolution changed during retreat.')
        fresh=normalized(native)
        if not 0<captured-self.capture_started<=.5:
            self.avoidance.diagnostic['steering_refresh_blocked']='not a recent registered escape'
            self.held_joystick.release()
            return None
        from .steering import prepare_escape_reference, refresh_escape
        panel=None if self.panel_policy.hidden else self.cfg['panel']
        view=self.avoidance.current_view
        accepted=self.refresh_map_provider('dispatch')
        probe=self.refresh_map_provider('dispatch',record=False)
        prepared=None
        if probe is None or probe(fresh,captured,panel) is None:
            # Corner selection belongs to the OLD immutable frame. Do it
            # before the final raw selection so its cost does not unnecessarily
            # age the pixels used to verify the leader, followers and route.
            prepared=prepare_escape_reference(image,view,self.capture_started,panel)
            newer=self.live_capture.latest(after=captured,max_age=.25)
            if newer is not None:
                native,captured=newer
                if native.size!=self.native_size:
                    self.held_joystick.release()
                    raise SetupError('LDPlayer resolution changed during retreat.')
                fresh=normalized(native)
        # Preparation never extends the existing adjacent-frame tracking limit.
        if not 0<captured-self.capture_started<=.5:
            self.avoidance.diagnostic['steering_refresh_blocked']='not a recent registered escape'
            self.held_joystick.release()
            return None
        previous_hidden=self.panel_policy.hidden
        from .defeat import defeat_screen
        if defeat_screen(fresh):
            self.held_joystick.release();return None
        try:self.ensure_combat_screen(fresh)
        except RunError:
            self.held_joystick.release();raise
        if previous_hidden!=self.panel_policy.hidden:
            self.held_joystick.release();return None
        refreshed=refresh_escape(image,plan,view,self.capture_started,
            fresh,captured,panel,
            self.avoidance.leader,self.avoidance.anchor_fraction,self.avoidance.diagnostic,
            self.warning_scanner.evidence if self.warning_scanner else None,
            party_radius=self.avoidance.party_radius,validated_view=accepted,
            prepared_reference=prepared)
        if refreshed is None:
            self.held_joystick.release();return None
        plan,self.avoidance.current_view=refreshed
        self.avoidance.diagnostic['steering_refreshed_from']=self.capture_started
        self.capture_started=captured;self.last_image=fresh
        self.last_video_frame=max(self.last_video_frame,captured)
        # Never rewind geometry to a pending scanner frame older than this
        # registered view. The scanner independently keeps observing flashes
        # and projects them forward; ordinary raw screen reads do not do this.
        self.last_scan_frame=max(self.last_scan_frame,captured)
        return fresh,plan

    def refresh_warning_frame(self,image,*,registered_only=False):
        """Register newer pixels before spending time planning a confirmed dodge.

        Warning geometry remains historical, projected through the new camera
        transform. Only the scene timestamp advances; confirmation time does not.
        The scanner independently continues looking for new/expanding warnings.
        """
        self.warning_refresh_registered=False
        self.warning_refresh_exact_map=False
        view=self.fast_map_view
        mask=self.fast_warning_mask
        if not (self.avoidance_mode=='Dodge' and self.held_joystick and self.live_capture and
                view is not None and mask is not None and mask.any() and
                time.monotonic()-self.capture_started>.25):return image
        # The scanner may have finished a newer registered warning while the
        # runner was reading the previous one. Consume that actual observation
        # before repeating camera registration on a raw frame. Its own source
        # clock and geometry remain intact; the normal screen guards still run.
        sample=(self.warning_scanner.sample(after=self.capture_started,max_age=.25)
                if self.warning_scanner else None)
        ready=(isinstance(sample,ScanFrame) and sample.view is not None and
               sample.view.background is not None and sample.mask is not None and
               sample.image.size==image.size and
               sample.mask.shape==image.size[::-1] and sample.mask.any() and
               0<sample.captured-self.capture_started<=.5 and
               0<=time.monotonic()-sample.captured<=.25)
        if ready:
            native,captured=sample.native,sample.captured
        else:
            if registered_only:return image
            video=self.live_capture.latest(after=self.capture_started,max_age=.25)
            if video is None:return image
            native,captured=video
        if native.size!=self.native_size:
            self.held_joystick.release()
            raise SetupError('LDPlayer resolution changed during retreat.')
        if not 0<captured-self.capture_started<=.5:return image
        fresh=sample.image if ready else normalized(native)
        from .steering import refresh_warning_view
        result=((sample.view,sample.mask) if ready else
                refresh_warning_view(image,view,mask,self.capture_started,fresh,captured,
                                     None if self.panel_policy.hidden else self.cfg['panel'],
                                     validated_view=self.refresh_map_provider('preplanning')))
        if result is None:return image
        from .defeat import defeat_screen
        if defeat_screen(fresh):
            self.held_joystick.release()
            raise RunError('Defeat screen appeared before retreat; rechecking the encounter.')
        hidden=self.panel_policy.hidden
        try:self.ensure_combat_screen(fresh)
        except RunError:
            self.held_joystick.release();raise
        if hidden!=self.panel_policy.hidden:
            self.held_joystick.release()
            # This verified UI transition is not a stage failure. Consume its
            # timestamp so the next read cannot rewind to the old layout, and
            # wait for new registered analysis without the recovery backoff.
            self.fast_map_view=self.fast_warning_mask=self.fast_raw_warning=None
            self.capture_started=captured;self.last_image=fresh
            self.last_video_frame=max(self.last_video_frame,captured)
            self.last_scan_frame=max(self.last_scan_frame,captured)
            return None
        self.fast_map_view,self.fast_warning_mask=result
        # The independent scanner owns new warning detection. This observation
        # carries only its already-confirmed geometry, never old raw pixels
        # presented as another flash on the new frame.
        import numpy as np
        self.fast_raw_warning=(sample.raw if ready and sample.raw is not None else
                               np.zeros_like(self.fast_warning_mask))
        if ready:
            self.warning_observed_at=sample.warning_at
            self.warning_refresh_registered=True
        self.capture_started=captured;self.last_image=fresh
        self.last_video_frame=max(self.last_video_frame,captured)
        self.last_scan_frame=max(self.last_scan_frame,captured)
        return fresh

    def observe_warning(self,image):
        if self.held_joystick and self.positioning:
            self.positioning.fight_input_seconds+=self.held_joystick.take_seconds()
        self.first_warning_input_at=None
        self.last_input_kind=None
        self.last_input_started=None
        self.last_input_ended=None
        observe_started=refresh_started=time.monotonic();original_captured=self.capture_started
        # A confirmed managed scan already has the geometry needed to plan.
        # Consume a newer completed scan if available, but leave raw camera
        # registration until the final escape refresh, after planning costs.
        final_refresh_only=bool(self.avoidance_mode=='Dodge' and self.held_joystick and
            self.live_capture and self.map_tracker is not None and self.warning_scanner and
            self.cfg.get('avoidance_input','Joystick drag')=='Joystick drag' and
            self.fast_map_view is not None and self.fast_map_view.background is not None and
            self.fast_warning_mask is not None and self.fast_warning_mask.shape==image.size[::-1] and
            self.fast_warning_mask.any())
        image=self.refresh_warning_frame(image,registered_only=True) if final_refresh_only else self.refresh_warning_frame(image)
        preplanning_seconds=time.monotonic()-refresh_started
        phase_times={'warning_refresh':round(preplanning_seconds,4)}
        preplanning_retry=False
        for attempt in range(2):
            if image is None:
                import numpy as np
                image=self.last_image
                plan=DodgePlan('checking',np.zeros((image.height,image.width),np.uint8),
                    tuple(round(v*s) for v,s in zip(self.avoidance.anchor_fraction,image.size)),
                    reason='DG Goal layout changed; waiting for a fresh registered warning frame.')
                self.avoidance.diagnostic=dict(layout_transition=True,preplanning_seconds=round(preplanning_seconds,3))
                self.last_warning_state=plan.state
                self.record_warning(image,plan,time.monotonic()-observe_started,0)
                return plan
            phase_started=time.perf_counter()
            if self.combat_checked_image is not image:
                try:self.ensure_combat_screen(image)
                except RunError:
                    if self.held_joystick:self.held_joystick.release()
                    raise
            phase_times['screen_guard']=round(phase_times.get('screen_guard',0)+time.perf_counter()-phase_started,4)
            now=time.monotonic()
            evidence=self.warning_scanner.evidence if self.warning_scanner else None
            view=self.fast_map_view
            retreating=bool(self.positioning and self.positioning.phase=='escape' and
                           self.positioning.warning_at is not None and now-self.positioning.warning_at<=6)
            # Do not centre a valid retreat solely because the parallel scanner
            # missed this camera step. Match current pixels and recheck the route;
            # there is no renewal from an old timestamp or an unverified pose.
            phase_started=time.perf_counter()
            if self.map_tracker is not None and self.held_joystick:
                view=self.retreat_scenery.observe(image,view,self.capture_started,
                    None if self.panel_policy.hidden else self.cfg['panel'],retreating)
            phase_times['scenery']=round(phase_times.get('scenery',0)+time.perf_counter()-phase_started,4)
            phase_started=time.perf_counter()
            plan=self.avoidance.update(image,now,self.fast_warning_mask,view,evidence,self.capture_started,self.fast_raw_warning,self.map_tracker is not None)
            phase_times['observation']=round(phase_times.get('observation',0)+time.perf_counter()-phase_started,4)
            if (not final_refresh_only or attempt or
                    (plan.state=='candidate' and plan.purpose in ('escape','gather') and
                     plan.destination is not None and plan.mapped_ground is not None and
                     plan.screen_to_map is not None)):break
            # A blocked or not-yet-near plan cannot use final escape refresh.
            # Reconsider it once on genuinely newer registered pixels before
            # updating the positioning episode. Never observe one source twice.
            preplanning_retry=True
            refresh_started=time.monotonic()
            fresh=self.refresh_warning_frame(image)
            preplanning_seconds+=time.monotonic()-refresh_started
            phase_times['warning_refresh']=round(preplanning_seconds,4)
            if fresh is image:break
            image=fresh
        self.avoidance.diagnostic['preplanning_seconds']=round(preplanning_seconds,3)
        self.avoidance.diagnostic['warning_refresh_from_scanner']=self.warning_refresh_registered
        self.avoidance.diagnostic['warning_refresh_exact_map']=self.warning_refresh_exact_map
        self.avoidance.diagnostic['single_final_refresh']=final_refresh_only and not preplanning_retry
        self.avoidance.diagnostic['warning_preplanning_retry']=preplanning_retry
        if self.capture_started!=original_captured:
            self.avoidance.diagnostic['warning_frame_refreshed_from']=original_captured
        self.avoidance.diagnostic['retreat_camera_recovered']=view is not None and self.fast_map_view is None
        plan.leader_verified=getattr(self.avoidance,'leader_verified',False)
        if self.warning_scanner:
            for event in self.warning_scanner.events():self.log(event)
            # Do not indefinitely refresh an optical-flow seed from its own output.
            if self.fast_map_view is None and self.map_tracker is None:
                self.warning_scanner.set_reference(image,self.avoidance.current_view,self.capture_started)
            self.warning_observed_at=self.avoidance.diagnostic.get('warning_observed_at') or self.warning_observed_at
        phase_started=time.perf_counter()
        if self.positioning is not None:
            self.positioning_engaged=self.positioning_engaged or boss_bar(image)
            seen=self.warning_scanner.last_confirmation() if self.warning_scanner else None
            if not isinstance(seen,(float,int)):seen=None
            # Go owns travel to the boss. A saved fighting spot pulls the boss
            # only after engagement; an actual warning always takes precedence.
            if self.positioning_engaged or not self.positioning.profile or plan.state in ('candidate','blocked'):
                plan=self.positioning.update(image,plan,self.avoidance.current_view,now,warning_seen=seen,
                                             observed_warning=getattr(self.avoidance,'raw_warning',None),
                                             captured=self.capture_started)
            if self.positioning.route_note:
                self.log(self.positioning.route_note)
                self.positioning.route_note=None
        phase_times['positioning']=round(time.perf_counter()-phase_started,4)
        phase_started=time.perf_counter()
        refreshed=self.refresh_escape_plan(image,plan)
        phase_times['dispatch_refresh']=round(time.perf_counter()-phase_started,4)
        self.avoidance.diagnostic['phase_seconds']=phase_times
        self.avoidance.diagnostic['exact_map_refresh_hits']=dict(self.exact_map_refresh_hits)
        if refreshed is None:
            self.last_warning_state=plan.state
            self.record_warning(image,plan,time.monotonic()-observe_started,0)
            return plan
        image,plan=refreshed
        result=self.movement.observe(plan,time.monotonic())
        if result:
            self.last_movement_result=result
            self.log(result)
        if self.positioning is not None:
            latest_confirmation=self.warning_scanner.last_confirmation() if self.warning_scanner else None
            if not isinstance(latest_confirmation,(float,int)):latest_confirmation=None
            plan=self.positioning.check_movement(plan,time.monotonic(),self.movement.unverified_since,latest_confirmation)
        processing=time.monotonic()-observe_started
        self.last_warning_state=plan.state
        self.warning_counts[plan.state]=self.warning_counts.get(plan.state,0)+1
        if plan.state in ('candidate','blocked') and now-self.last_avoidance_log>2:
            self.log(f'Avoidance {self.avoidance_mode.lower()}: '+
                     (f'{"walkable-map" if plan.mapped_ground is not None else "visual ground"} candidate {plan.destination}. {plan.reason}' if plan.destination else plan.reason))
            self.last_avoidance_log=now
        if now-self.last_diagnostic_log>=10 or (plan.state=='checking' and self.warning_counts[plan.state]==1):
            if self.warning_scanner:self.log(f'Fast warning scan: {self.warning_scanner.stats()}')
            if hasattr(self.live_capture,'stats'):self.log(f'Video freshness: {self.live_capture.stats()}')
            self.log(f'DG Goal state: {self.panel_policy.diagnostic(now)}')
            self.log(f'Avoidance check: {plan.state}; {self.avoidance.diagnostic}; processing={processing:.2f}s; frame age={time.monotonic()-self.capture_started:.2f}s.')
            self.last_diagnostic_log=now
        if self.avoidance_mode!='Dodge':
            self.record_warning(image,plan,processing,0)
            self.show_plan(image,plan)
            return plan
        use_joystick=self.cfg.get('avoidance_input','Joystick drag')=='Joystick drag' and plan.mapped_ground is not None
        eligible=plan.state=='candidate' and plan.destination is not None
        held_origin=self.active_joystick_origin()
        gesture=escape_gesture(image,plan,held_origin=held_origin) if eligible and use_joystick else None
        continuing=bool(self.held_joystick and self.held_joystick.active)
        previous_move=self.dodging.last_move
        episode=self.positioning.input_episode_at if self.positioning is not None else None
        points=self.dodging.points(image,plan,time.monotonic(),self.capture_started,
            continuation=continuing,episode=episode) if not use_joystick or not eligible or gesture else []
        if self.held_joystick and (not gesture or not points):
            if gesture or not self.hold_retreat_position(image,plan):self.held_joystick.release()
        if plan.purpose=='gather' and gesture is None:points=[]
        if eligible and use_joystick and gesture is None:
            if now-self.last_stale_warning_log>2:
                self.log('Waiting for a visible joystick and a verified straight escape route.')
                self.last_stale_warning_log=now
            points=[]
        if plan.destination and not points and time.monotonic()-self.capture_started>.9:
            if now-self.last_stale_warning_log>2:
                self.log('Warning detected, but the image became too old to use. Refreshing before movement.')
                self.last_stale_warning_log=now
        announce_input=bool(points and not (continuing and self.held_joystick.purpose==plan.purpose))
        sent=0
        self.first_warning_input_at=None
        self.last_input_kind=None
        self.last_input_started=None
        self.last_input_ended=None
        if gesture and points:
            # Direct mode retains contact; its independent watchdog releases on
            # pause, stop or stale planning. Older capture devices use one swipe.
            if self.control.paused.is_set():
                self.control.check()
                self.avoidance.reset()
                return plan
            self.control.check()
            if time.monotonic()-self.capture_started<=.9:
                x1,y1,x2,y2,duration=gesture
                if plan.purpose=='gather':
                    deadline=getattr(plan,'gather_until',None)
                    remaining=(deadline-time.monotonic() if isinstance(deadline,(int,float)) and math.isfinite(deadline) else 0.)
                    duration=min(duration,max(0,int(remaining*1000)))
                    if duration<=0:
                        if self.held_joystick:self.held_joystick.release('gather-expired')
                        self.dodging.last_move=previous_move if continuing else -float('inf')
                        if not continuing:self.dodging.attempts=max(0,self.dodging.attempts-1)
                        self.record_warning(image,plan,processing,0)
                        return plan
                factor=self.native_size[0]/780
                self.first_warning_input_at=time.monotonic()
                self.last_input_started=self.first_warning_input_at
                held=False
                if self.held_joystick:
                    from .capture import InputNotReady
                    try:
                        held=self.held_joystick.steer((x1*factor,y1*factor),(x2*factor,y2*factor),self.capture_started,plan.purpose,
                            expected_origin=tuple(v*factor for v in held_origin) if held_origin is not None else None,max_hold_seconds=duration/1000,
                            not_after=plan.gather_until if plan.purpose=='gather' else None)
                    except InputNotReady:
                        self.held_joystick.release()
                    if not held:
                        self.first_warning_input_at=self.last_input_started=None
                        # Rejected plans must not consume the retry budget or
                        # masquerade as delivered movement in the log.
                        self.dodging.last_move=previous_move if continuing else -float('inf')
                        if not continuing:self.dodging.attempts=max(0,self.dodging.attempts-1)
                        if now-self.last_stale_warning_log>2:
                            self.log(f'Joystick input not sent: frame age {time.monotonic()-self.capture_started:.2f}s or control not ready; refreshing.')
                            self.last_stale_warning_log=now
                        self.record_warning(image,plan,processing,0)
                        return plan
                else:
                    self.adb.swipe(x1*factor,y1*factor,x2*factor,y2*factor,duration)
                self.last_input_ended=time.monotonic()
                self.last_input_kind='joystick'
                self.warning_drags+=1
                sent=1
                if self.positioning is not None:self.positioning.input_sent(plan,self.first_warning_input_at,0 if held else duration/1000)
                self.panel_policy.dodge_input(time.monotonic())
                if self.control.paused.is_set():
                    self.record_warning(image,plan,processing,sent)
                    self.control.check()
                    self.avoidance.reset()
                    self.movement=MovementVerifier()
                    return plan
                self.control.check()
            points=[]
        for x,y in points:
            # No menus, boss selection, or auto controls are touched by this path.
            # Check stop/pause again between taps and discard a plan after any pause.
            if self.control.paused.is_set():
                self.control.check()
                self.avoidance.reset()
                self.movement=MovementVerifier()
                return plan
            self.control.check()
            if time.monotonic()-self.capture_started>1.3: break
            if not sent:self.first_warning_input_at=time.monotonic()
            if not sent:self.last_input_started=self.first_warning_input_at
            self.tap(x,y)
            # Record the first accepted tap before a pause/stop can interrupt
            # the second tap. Joystick accounting already happens at dispatch.
            if not sent and self.positioning is not None:self.positioning.input_sent(plan,self.first_warning_input_at)
            self.last_input_kind='tap'
            self.last_input_ended=time.monotonic()
            self.panel_policy.dodge_input(time.monotonic())
            sent+=1
            self.warning_taps+=1
        if sent:
            if announce_input:
                reaction=(f'; {self.first_warning_input_at-self.warning_observed_at:.2f}s since confirmed flash' if self.warning_observed_at is not None else '')
                self.log(f'Movement sent ({plan.purpose}): {"held joystick toward" if self.held_joystick and gesture else "joystick toward" if gesture else "ground"} {plan.destination}; frame age {self.first_warning_input_at-self.capture_started:.2f}s{reaction}. Damage avoidance unverified.')
            if self.movement.pending is None:self.last_movement_result=None
            self.movement.started(plan,self.first_warning_input_at)
        self.record_warning(image,plan,processing,sent)
        self.show_plan(image,plan)
        return plan

    def wait_combat_frame(self):
        # screen() already waits for a new scanner sample. Adding a separate
        # timer here delays a flash that was published while planning finished.
        self.control.check()
        if self.warning_scanner is None or self.warning_scanner.error:
            self.control.wait(.025)
        elif getattr(self,'last_warning_state',None)=='clear':
            ready=getattr(self.warning_scanner,'warning_ready',None)
            if isinstance(ready,threading.Event):
                # Idle party/route checks must not compete with the independent
                # warning scanner. A confirmed warning wakes this wait at once.
                deadline=time.monotonic()+.2
                while time.monotonic()<deadline:
                    self.control.check()
                    if ready.wait(min(.025,max(0,deadline-time.monotonic()))):
                        ready.clear();break
                self.control.check()

    def record_warning(self,image,plan,processing,sent):
        if self.diagnostics:
            contact_snapshot=getattr(self.held_joystick,'snapshot',None)
            self.diagnostics.offer(image,dict(state=plan.state,reason=plan.reason,
                destination=plan.destination,party=plan.party,anchor=plan.anchor,
                movement_purpose=plan.purpose,
                current_formation_clear=getattr(plan,'current_formation_clear',False),
                joystick_contact=contact_snapshot() if callable(contact_snapshot) else None,
                boss_panel=self.panel_policy.diagnostic(time.monotonic()),
                whole_party_clear=plan.whole_party_clear,taps_sent=sent if self.last_input_kind=='tap' else 0,
                drags_sent=sent if self.last_input_kind=='joystick' else 0,
                input_kind=self.last_input_kind,
                frame_captured_monotonic=self.capture_started,
                input_started_monotonic=self.last_input_started,input_ended_monotonic=self.last_input_ended,
                movement_result=self.last_movement_result,
                movement_pending=self.movement.pending is not None,
                # This is the failed attempt's start time, not the time its
                # failure was reported. It survives a later pending retry.
                movement_unverified_since_monotonic=self.movement.unverified_since,
                positioning_warning_at_monotonic=getattr(self.positioning,'warning_at',None),
                positioning_phase_at_monotonic=getattr(self.positioning,'phase_at',None),
                positioning_escape_source_at_monotonic=getattr(self.positioning,'escape_source_at',None),
                positioning_steering_stopped_at_monotonic=getattr(self.positioning,'steering_stopped_at',None),
                character_health_percent=read_health(image),
                health_scope='main character only',
                warning_to_input_seconds=round(self.first_warning_input_at-self.warning_observed_at,3) if sent and self.warning_observed_at is not None else None,
                processing_seconds=round(processing,3),
                frame_age_seconds=round(time.monotonic()-self.capture_started,3),
                detection=self.avoidance.diagnostic))

    def active_joystick_origin(self):
        hold=self.held_joystick
        if not hold or not hold.active:return None
        origin=getattr(hold,'origin',None)
        if not isinstance(origin,(tuple,list)) or len(origin)!=2:return None
        factor=self.native_size[0]/780
        return tuple(v/factor for v in origin)

    def hold_retreat_position(self,image,plan=None):
        """Briefly park a verified clear formation through a recent warning.

        A failed route or missing camera is not a safe arrival. Centred input
        suppresses attacks as well as Auto travel, so it must not substitute
        for completing an escape or remain after the recent warning window.
        """
        position=self.positioning
        now=time.monotonic()
        if (self.avoidance_mode!='Dodge' or not self.held_joystick or not position or
                position.phase!='escape' or position.last_escape_input is None or
                position.warning_at is None or not 0<=now-position.warning_at<2.5):return False
        if position.retreat_expired(now,hold=True):return False
        if not 0<=now-self.capture_started<=.4:return False
        if (plan is None or plan.state!='holding' or plan.purpose!='wait' or
                not getattr(plan,'current_formation_clear',False) or not plan.leader_verified or
                plan.mapped_ground is None or plan.screen_to_map is None or
                plan.danger.shape!=image.size[::-1] or
                plan.mapped_ground.shape!=plan.danger.shape or not plan.danger.any()):return False
        import cv2
        clearance=cv2.distanceTransform((plan.danger==0).astype('uint8'),cv2.DIST_L2,5)
        for index,(x,y) in enumerate((plan.anchor,*plan.party)):
            margin=(position.party_radius if index==0 else max(90,position.party_radius))+45
            if (not 0<=x<image.width or not 0<=y<image.height or
                    not plan.mapped_ground[y,x] or clearance[y,x]<margin):return False
        from .joystick import joystick_center
        from .capture import InputNotReady
        origin=self.active_joystick_origin()
        center=origin or joystick_center(image)
        if center is None:return False
        factor=self.native_size[0]/780
        point=tuple(v*factor for v in center)
        was_holding=self.held_joystick.active and self.held_joystick.purpose=='wait'
        try:sent=self.held_joystick.steer(point,point,self.capture_started,'wait',expected_origin=point if origin else None)
        except InputNotReady:return False
        if sent:
            self.panel_policy.dodge_input(time.monotonic())
            if not was_holding:self.log('Visible party is clear; briefly holding position through the recent warning.')
        return sent

    def revive_character(self):
        """Verify safe revival before either approach or combat can resume."""
        from .defeat import defeat_screen,safe_revive
        self.in_combat=False
        image=self.screen()
        if defeat_screen(image):
            hit=safe_revive(image)
            if hit:
                def validate(fresh):
                    current=safe_revive(fresh)
                    return (current.x,current.y) if current else None
                if self.tap(hit.x,hit.y,validate):self.log('Choosing safe revival; instant-revival items are not used.')
            raise RunError('Waiting for safe revival before retrying the same boss.')
        health=read_health(image)
        if health is None or health<=0:raise RunError('Waiting to verify health after revival.')
        if not dungeon_visible(image):raise RunError('Waiting for the dungeon after revival.')

    def resume_after_defeat(self,index):
        """Use safe revival and reselect the same verified boss after respawn."""
        self.revive_character()
        self.restore_boss_panel()
        if self.cfg.get('clear_mobs',False):
            self.log(f'Boss {index+1}: retrying the optional mob approach after revival.')
            approach=self.clear_approach(index)
            self.start_after_approach(index,approach)
        else:self.start_encounter(index)
        self.defeat_pending=False
        self.log(f'Boss {index+1}: revived; resuming this boss without repeating cleared bosses.')

    def check_defeat(self,image,index):
        from .defeat import defeat_screen
        if defeat_screen(image):
            if self.held_joystick:self.held_joystick.release()
            self.approach_combat_index=None
            self.approach_quiet_since=None
            self.approach_quiet_observed_at=None
            self.defeat_pending=True
            raise RunError(f'Character defeated at boss {index+1}; preparing safe revival and retry.')

    def wait_with_avoidance(self,index):
        timed=self.cfg['mode']=='Per-boss timers'
        low,high=self.cfg['waits'][index]
        minimum=random.uniform(low,high) if timed else 0
        budget=minimum+8 if timed else self.cfg['max_wait']
        self.log(f'Boss {index+1}: {self.avoidance_mode.lower()} avoidance while checking its skull.'+
                 (f' Random wait {minimum:.1f}s.' if timed else ''))
        started=self.control.active_time()
        consecutive=missing=0
        obscured=0
        approach_idle_since=None
        while self.control.active_time()-started<budget:
            image=self.screen()
            self.check_defeat(image,index)
            try:
                self.ensure_combat_screen(image)
                obscured=0
            except RunError:
                obscured+=1
                if obscured>=4: raise
                self.avoidance.reset()
                self.control.wait(.25)
                continue
            hidden=self.panel_policy.hidden
            # Dispatch from this fresh frame before list/portrait matching.
            # Matching every row first previously aged all warning plans past
            # the direct joystick's 400ms input limit.
            plan=self.observe_warning(image)
            # A retreat may have registered newer pixels during planning. Keep
            # subsequent HUD decisions attached to that same verified frame.
            if self.last_image is not None and self.combat_checked_image is self.last_image:
                image=self.last_image;hidden=self.panel_policy.hidden
            visible={} if hidden else self.visible(image,only=index)
            defeated=index in visible and self.row_status(image,index,visible[index])[0]=='skull'
            consecutive=consecutive+1 if defeated else 0
            if consecutive>=2 and self.control.active_time()-started>=minimum:
                self.log(f'Boss {index+1}: defeated (skull confirmed).')
                self.approach_combat_index=None
                return
            boss_visible=boss_bar(image)
            # Warning evaluation and movement own this frame before an optional
            # skull inspection can open a panel over the floor.
            from .preclear import enemy_bars
            enemies=boss_visible or (enemy_bars(image,None if hidden else self.cfg['panel']) if not self.panel_policy.boss_seen else 0)
            action=self.panel_policy.update(enemies,time.monotonic(),boss=boss_visible,framed_enemies=True)
            recent_warning=self.avoidance.confirmed_at is not None and time.monotonic()-self.avoidance.confirmed_at<2
            current_warning=getattr(plan,'state',None) in ('checking','candidate','blocked','holding')
            retreat_holding=getattr(self.positioning,'phase',None)=='escape'
            if retreat_holding:
                expired=getattr(self.positioning,'retreat_expired',None)
                if callable(expired):retreat_holding=not expired(time.monotonic(),hold=True)
            warning_pending=current_warning or retreat_holding
            # An expired escape label is not current warning evidence, for
            # either normal Go or a boss pulled during clearing. In particular,
            # a pet's ambiguous red bar must not veto a fresh skull inspection
            # forever after all movement and warning holds have ended.
            self.retry_approach_combat(index,image,visible,
                quiet=not defeated and not recent_warning and not current_warning and not retreat_holding and self.fast_warning_mask is None)
            inspect_retreat=self.panel_policy.stale_retreat_inspection(
                time.monotonic(),recent_warning or self.fast_warning_mask is not None or getattr(plan,'state',None)=='checking',
                # Match the DG Goal tap deadline, not the stricter joystick
                # deadline: scanner processing jitter must not reset quiet
                # inspection forever. No movement is permitted by this test.
                time.monotonic()-self.capture_started<=.9)
            # A Go click is not proof that travel started. Revalidate this same
            # row after sustained inactivity, never during enemies or a retreat.
            approach_idle=(not self.panel_policy.boss_seen and not enemies and not hidden
                and not defeated and index in visible and not recent_warning and not warning_pending
                and self.fast_warning_mask is None and time.monotonic()>=self.panel_policy.reopen_after
                and not (self.positioning and self.positioning.trail.moving(time.monotonic())))
            if approach_idle:
                if approach_idle_since is None:approach_idle_since=self.control.active_time()
                elif self.control.active_time()-approach_idle_since>=15:
                    self.log(f'Boss {index+1}: no combat after Go; rechecking and retrying this same boss.')
                    if self.held_joystick:self.held_joystick.release()
                    self.in_combat=False
                    try:self.start_encounter(index)
                    finally:self.in_combat=True
                    # Rebuild capture, route history and positioning from this
                    # new Go, just as for the first approach or a safe revival.
                    raise RunError(f'Boss {index+1}: Go retried; refreshing encounter monitoring.')
            else:approach_idle_since=None
            can_inspect=action=='expand' and inspect_retreat
            if can_inspect and warning_pending:
                # A dodge can deselect a living boss, hiding only its top HUD.
                # Framed battlefield HP bars still mean combat is in progress.
                can_inspect=enemy_bars(image,None if hidden else self.cfg['panel'])==0
            if action and self.avoidance_mode=='Dodge' and not defeated and not recent_warning and (not warning_pending or can_inspect) and self.fast_warning_mask is None:
                if self.toggle_boss_panel(image,action,deferred=True):
                    if warning_pending and can_inspect:
                        self.log(f'Boss {index+1}: boss bar absent and fresh warning checks quiet; reopening DG Goal to verify the skull despite an unfinished retreat.')
                    consecutive=missing=0
                    continue
            missing=missing+1 if not hidden and index not in visible else 0
            if missing>=3 and not warning_pending and not recent_warning and self.fast_warning_mask is None:
                self.avoidance.reset()
                self.in_combat=False
                try:
                    self.seek(index)
                finally:
                    self.in_combat=True
                self.avoidance.reset()
                missing=0
            self.wait_combat_frame()
        raise RunError(f'Boss {index+1}: no confirmed skull before the wait limit. Recheck the fight.')

    def verify_reward_mode(self):
        """Resolve the reward affordance outside combat only.

        Two fresh observations must agree. A complete Hero label or Moonclaw
        name plus its shared chest supports end-of-run rewards, including an
        own-character party. Saved rosters and waypoints stay intact.
        """
        from .navigation import map_family
        from .dungeon_mode import detect_dungeon_mode,shared_reward_evidence
        family=map_family(self.cfg.get('catalog_id',''))
        if family!='f1004' or getattr(self,'reward_mode_confirmed',False):return
        previous=None
        for _ in range(3):
            image=self.screen()
            captured=getattr(self,'capture_started',None)
            pause_generation=self.control.paused.generation
            found=detect_dungeon_mode(image)
            shared=shared_reward_evidence(image) if found is None or found==(family,'normal') else None
            policy=None;proof=None
            if found is not None and found[0]==family:
                policy='shared' if found[1]=='hero' else 'individual'
                proof=f'Moonclaw ({"Hero" if found[1]=="hero" else "Normal"}) label'
            if shared is not None and shared.family==family:
                policy='shared';proof='Moonclaw name and shared reward chest'
            self.control.check()
            if self.control.paused.generation!=pause_generation:
                previous=None;continue
            key=(family,policy) if policy else None
            fresh=(previous is not None and isinstance(captured,(int,float))
                   and isinstance(previous[2],(int,float))
                   and image is not previous[1] and captured>previous[2]
                   and pause_generation==previous[3])
            if key is not None and fresh and key==previous[0]:
                # A chest proves a reward affordance, not Normal/Hero mode or
                # whether teammates belong to this player. Keep that separate.
                self.reward_policy=policy
                self.reward_mode_confirmed=True
                if found is not None:
                    self.reward_catalog_id=('S_' if found[1]=='hero' else '')+family
                reward=('the floating red chest ! for shared end-of-run rewards' if policy=='shared'
                        else 'individual boss chests for solo rewards')
                self.log(f'Detected {proof} on two fresh screens; using {reward}.')
                return
            previous=(key,image,captured,pause_generation) if key is not None else None
            self.control.wait(.15)
        if not getattr(self,'reward_mode_unknown_logged',False):
            self.log('Moonclaw reward mode is not visually verified; keeping the selected catalog loot policy and checking again after the next boss.')
            self.reward_mode_unknown_logged=True

    def solo_rewards(self,verify=False):
        from .solo_loot import solo_dungeon
        if verify:self.verify_reward_mode()
        if getattr(self,'reward_mode_confirmed',False):
            return self.reward_policy=='individual'
        return solo_dungeon({'catalog_id':getattr(self,'reward_catalog_id',self.cfg.get('catalog_id'))})

    def restart(self):
        restarted=False
        for index, step in enumerate(self.cfg["restart"]):
            if self.solo_rewards() and index<3:
                continue  # Solo rewards were claimed beside each confirmed skull.
            if index>=3:self.control.check_boundary()
            self.emit('stage',('Claiming rewards: ' if index<3 else 'Restarting: ')+step['name'])
            self.log(f"Restart: {step['name']}")
            self.recover(lambda: self.restart_step(index, step))
            restarted=restarted or index>=3
        if restarted:self.control.wait(self.cfg["load_wait"])

    def collect_solo_chest(self,index,drain=True):
        from .solo_loot import reward_action,world_chest,unavailable_close,ticket_open
        self.emit('stage',f'Collecting solo boss {index+1} chest')
        if not hasattr(self,'solo_loot_progress'):self.solo_loot_progress={}
        progress=self.solo_loot_progress.setdefault(index,dict(opened=False,confirmed=False,
            skull_verified=False,chest_clicked_at=-float('inf')))
        previous=None;last_click=-float('inf');empty_since=None
        loot_search=None
        for _ in range(60):
            image=self.screen()
            action,hit=reward_action(image)
            if action=='not-free' and progress.get('awaiting_reward'):
                # A slow response must not spend another ticket on the same
                # chest or dismiss the dialog while its reward is arriving.
                previous=None;self.control.wait(.2);continue
            if action=='not-free' and self.cfg.get('solo_loot_tickets',False):
                hit=ticket_open(image)
                if hit is not None:action='open-ticket'
            if action=='not-free':
                hit=unavailable_close(image) if progress.get('inspecting') else None
                if hit is None:
                    raise RunError(f'Boss {index+1}: chest is not visibly free. No paid opening sent; checking again.')
                action='skip-chest'
            if action is None:
                if not progress['skull_verified']:
                    # A retry may begin with the list hidden by the previous
                    # attempt. Establish defeat before hiding it for loot.
                    if panel_control(image,self.cfg['panel'],'expand') is not None:
                        self.restore_boss_panel();previous=None;continue
                    try:self.ensure_dungeon_screen(image)
                    except RunError:
                        previous=None;self.control.wait(.2);continue
                    visible=self.visible(image)
                    if index not in visible:
                        self.seek(index);previous=None;continue
                    kind,skull=self.row_status(image,index,visible[index])
                    if kind!='skull':raise RunError('Solo loot needs the defeated boss skull before collecting.')
                    progress['skull_verified']=True
                if not dungeon_visible(image):
                    previous=None;self.control.wait(.2);continue
                if progress['confirmed'] and not progress.get('scan_remaining'):
                    self.restore_boss_panel()
                    self.log(f'Boss {index+1}: solo reward confirmation closed; continuing.')
                    return
                if progress.get('awaiting_reward',progress['opened'] and not progress['confirmed']):
                    # Wait for its rewards, rather than double-clicking Open.
                    self.control.wait(.2);continue
                # DG Goal can cover the entire collectible chest. Its skull
                # remains verified while we expose and collect the world loot;
                # seeking the row again here would immediately cover it again.
                if panel_control(image,self.cfg['panel'],'collapse') is not None:
                    self.toggle_boss_panel(image,'collapse')
                    previous=None;continue
                if panel_control(image,self.cfg['panel'],'expand') is None:
                    previous=None;self.control.wait(.2);continue
                action='chest';hit=world_chest(image,None,progress.get('candidate_index',0),progress.get('chest_attempt',0))
                if hit is None and not progress['confirmed'] and not progress.get('skipped_chests',0):
                    # A defeated boss can leave loot offscreen after a dodge.
                    # Repeated screenshots alone cannot bring that loot back.
                    if empty_since is None:empty_since=time.monotonic()
                    if time.monotonic()-empty_since>=2:
                        from .loot_search import LootSearch,search_goal
                        if loot_search is None:
                            nav=navigator_for_config(dict(self.cfg,avoidance_mode='Preview'))
                            positioning=getattr(self,'positioning',None) if getattr(self,'positioning_index',None)==index else None
                            loot_search=LootSearch(nav,search_goal(self.cfg,index,positioning))
                            self.log(f'Boss {index+1}: chest not visible after defeat; returning toward the fight to find loot.')
                        # Recognition may be slow: plan from a fresh screenshot.
                        fresh=self.screen(raw=True)
                        if (reward_action(fresh)[0] is not None or
                                panel_control(fresh,self.cfg['panel'],'expand') is None):
                            previous=None;continue
                        gesture=loot_search.gesture(fresh,self.capture_started)
                        if gesture and time.monotonic()-self.capture_started<=.9:
                            self.control.check();x1,y1,x2,y2,ms=gesture
                            factor=self.native_size[0]/780
                            self.adb.swipe(x1*factor,y1*factor,x2*factor,y2*factor,ms)
                            previous=None
                    self.control.wait(.2);continue
                if hit is None and (progress['confirmed'] or progress.get('skipped_chests',0)):
                    if empty_since is None:empty_since=time.monotonic()
                    if time.monotonic()-empty_since>=2:
                        progress['scan_remaining']=False
                        self.restore_boss_panel()
                        outcome='rewards confirmed' if progress['confirmed'] else 'no permitted chest opening found; loot skipped'
                        self.log(f'Boss {index+1}: {outcome}; no additional eligible chest visible. Continuing.')
                        return
                else:empty_since=None
            if hit is not None:
                # Collection has an animation before GRATZ. A second chest tap
                # during that transition can open the reward item's tooltip.
                if action=='chest' and time.monotonic()-progress['chest_clicked_at']<5:
                    previous=None;self.control.wait(.2);continue
                stable=(previous is not None and previous[0]==action and
                        abs(previous[1].x-hit.x)<4 and abs(previous[1].y-hit.y)<4)
                previous=(action,hit)
                if stable and time.monotonic()-last_click>=1:
                    self.control.check()
                    if action in ('open','open-ticket'):
                        def validate_open(fresh):
                            current,current_hit=reward_action(fresh)
                            if action=='open-ticket':
                                if not self.cfg.get('solo_loot_tickets',False):return None
                                current_hit=ticket_open(fresh)
                            elif current!='open':return None
                            return (current_hit.x,current_hit.y) if current_hit is not None else None
                        if not self.tap(hit.x,hit.y,validate_open):
                            previous=None;self.control.wait(.2);continue
                    else:self.tap(hit.x,hit.y)
                    last_click=time.monotonic();previous=None
                    progress['opened']|=action in ('open','open-ticket')
                    progress['confirmed']|=action=='confirm'
                    if action in ('open','open-ticket'):progress['awaiting_reward']=True
                    if action=='chest':
                        progress['chest_attempt']=progress.get('chest_attempt',0)+1
                        progress['chest_clicked_at']=last_click
                        progress['inspecting']=True
                        progress['opened']=False
                    if action=='confirm':
                        progress['awaiting_reward']=False
                        progress['opened']=False
                        progress['scan_remaining']=drain
                        progress['inspecting']=False
                        progress['candidate_index']=0
                        progress['chest_attempt']=0
                    if action=='skip-chest':
                        progress['skipped_chests']=progress.get('skipped_chests',0)+1
                        progress['candidate_index']=progress.get('candidate_index',0)+1
                        progress['chest_attempt']=0
                        progress['inspecting']=False
                        progress['chest_clicked_at']=-float('inf')
                    label={'chest':'collecting world chest','open':'opening free chest',
                           'open-ticket':'opening chest using 1 DG ticket',
                           'confirm':'confirming rewards','dismiss-item':'closing reward item details',
                           'skip-chest':'closing a chest without a permitted opening; checking the next chest'}[action]
                    self.log(f'Boss {index+1}: {label}.')
            else:previous=None
            self.control.wait(.2)
        raise RunError(f'Boss {index+1}: solo chest sequence not verified; rechecking this boss before advancing.')

    def step_hit(self, image, step):
        if step['template']=='snakebog/step-1.png':
            alert=Image.open(resolve_template('snakebog/reward-alert.png')).convert('RGB')
            badges=matches(image,alert,(.03,.40,.17,.53),self.cfg['threshold'])
            if len(badges)==1:
                return badges[0]
        template = Image.open(resolve_template(step['template'])).convert('RGB')
        x, y = step['point']
        box = [max(0,x-.10),max(0,y-.055),min(1,x+.10),min(1,y+.055)]
        hits = matches(image, template, box, self.cfg['threshold'], scales=(1,))
        if step['template']=='snakebog/step-1.png':
            # Native capture without the bright sparkle baked into the video sample.
            alternate=Image.open(resolve_template('snakebog/chest-native.png')).convert('RGB')
            hits += matches(image,alternate,box,self.cfg['threshold'],scales=(1,))
        return max(hits,key=lambda h:h.score) if hits else None

    def later_optional_screen(self, image, index):
        for later in self.cfg['restart'][index+1:]:
            if self.step_hit(image,later):
                return later['name']
            if not later.get('optional'):
                break
        if index == len(self.cfg['restart'])-1 and self.portraits:
            if self.skull_order:
                try:
                    self.ensure_dungeon_screen(image)
                    rows=self.status_rows(image)
                    if rows and all(row[0]=='go' for row in rows): return 'new dungeon Go list'
                except RunError:
                    pass
                return None
            visible=self.visible(image)
            if 0 in visible and self.row_status(image,0,visible[0])[0] == 'go':
                return 'first boss'
        return None

    def restart_step(self, index, step):
        confirmed = None
        for _ in range(45):
            if index>=3:self.control.check_boundary()
            image=self.screen()
            if step.get('auto_wait'):
                next_screen=self.later_optional_screen(image,index)
                if next_screen:
                    self.log(f"Timed reward screen passed; recognized {next_screen}.")
                    return
                self.control.wait(.35)
                continue
            hit=self.step_hit(image,step)
            if hit:
                if confirmed and abs(hit.x-confirmed.x)<5 and abs(hit.y-confirmed.y)<5:
                    # Recheck immediately before tapping: Clear Reward can vanish in five seconds.
                    self.control.check()
                    fresh=self.screen()
                    current=self.step_hit(fresh,step)
                    if current:
                        if index>=3:self.control.check_boundary()
                        self.tap(current.x+step['offset'][0],current.y+step['offset'][1])
                        self.control.wait(step['delay'])
                        return
                    confirmed=None
                    continue
                confirmed=hit
            else:
                confirmed=None
                if step.get('optional'):
                    next_screen=self.later_optional_screen(image,index)
                    if next_screen:
                        self.log(f"{step['name']} already passed; recognized {next_screen}.")
                        return
            self.control.wait(.35)
        raise RunError(f"Could not recognize '{step['name']}' or its allowed next screen.")

    def start_encounter(self,index,*,require_quiet=False):
        # A released drag can rebound to the top between seek and the final tap.
        # Reacquire this same learned boss; never advance the index on a retry.
        for attempt in range(4):
            self.control.check()
            kind,hit=self.seek_ordered(index) if self.skull_order else self.seek(index)
            if kind=='skull':
                self.approach_combat_index=None
                return None
            def validate(image):
                self.ensure_dungeon_screen(image)
                if require_quiet:
                    self.check_defeat(image,index)
                    from .preclear import enemy_bars,mob_target_bar
                    seen=self.warning_scanner.last_confirmation() if self.warning_scanner else None
                    recent=any(isinstance(at,(int,float)) and 0<=time.monotonic()-at<2
                               for at in (seen,self.avoidance.confirmed_at))
                    if (recent or self.fast_warning_mask is not None or boss_bar(image) or
                            mob_target_bar(image) or enemy_bars(image,self.cfg['panel'])):
                        self.approach_quiet_since=None;self.approach_quiet_observed_at=None
                        raise RunError('Combat or warning evidence returned before the approach retry; watching this same boss without Go.')
                visible=self.visible(image)
                if index in visible:
                    kind,current=self.row_status(image,index,visible[index])
                    if kind=='go': return current.x,current.y
                    if kind=='skull': return None
                raise EncounterChanged(f'Boss {index+1} moved before the encounter click.')
            try:
                if not self.tap(hit.x,hit.y,validate): return None
                self.go_at=time.monotonic()
                self.approach_combat_index=None
                self.approach_quiet_since=None
                self.approach_quiet_observed_at=None
                self.panel_policy.begin_encounter()
                self.positioning=None
                from .steering import RetreatScenery
                self.retreat_scenery=RetreatScenery()
                self.go_capture=(self.last_image,self.capture_started) if self.last_image is not None else None
                self.log(f"Boss {index+1}/{self.cfg['bosses']}: portrait and Go verified; starting encounter.")
                return hit
            except EncounterChanged:
                if attempt==3:
                    raise RunError(f'Boss {index+1} still changes before clicking after 4 automatic checks.')
                self.log(f'Boss {index+1}: row changed before clicking; automatically finding and verifying it again ({attempt+1}/3).')
                self.control.wait(.35)

    def start_after_approach(self,index,result):
        """Observe existing combat without clicking Go or claiming its identity."""
        if isinstance(result,ApproachCombat) and result.index==index:
            image=self.screen()
            self.check_defeat(image,index)
            self.ensure_combat_screen(image)
            if boss_bar(image) and 0<=time.monotonic()-self.capture_started<=.9:
                if self.held_joystick:self.held_joystick.release()
                self.positioning=None;self.positioning_index=None;self.positioning_engaged=False
                self.go_capture=None;self.go_at=None
                from .steering import RetreatScenery
                self.retreat_scenery=RetreatScenery()
                self.panel_policy.begin_encounter()
                self.panel_policy.update(True,time.monotonic(),boss=True,framed_enemies=True)
                self.approach_combat_index=index
                self.approach_quiet_since=None;self.approach_quiet_observed_at=None
                self.log(f'Boss {index+1}: boss combat observed during the approach; releasing travel and checking this requested boss without another Go. The HUD alone does not identify the boss.')
                return result
        self.restore_boss_panel()
        return self.start_encounter(index)

    def retry_approach_combat(self,index,image,visible,quiet):
        """A different fight ending cannot strand this still-unfinished target."""
        if getattr(self,'approach_combat_index',None)!=index:return
        from .preclear import enemy_bars,mob_target_bar
        captured=self.capture_started
        now=self.control.active_time()
        fresh=0<=time.monotonic()-captured<=.9
        prior=self.approach_quiet_observed_at
        if prior is not None and captured<=prior:
            self.approach_quiet_since=None
            return
        self.approach_quiet_observed_at=captured
        if prior is not None and captured-prior>2:self.approach_quiet_since=None
        clear=(quiet and fresh and not self.panel_policy.hidden and index in visible and
            self.row_status(image,index,visible[index])[0]=='go' and not boss_bar(image) and
            not mob_target_bar(image) and not enemy_bars(image,self.cfg['panel']))
        if not clear:
            self.approach_quiet_since=None
            return
        if self.approach_quiet_since is None:self.approach_quiet_since=now
        if now-self.approach_quiet_since<15:return
        self.log(f'Boss {index+1}: combat has stayed quiet but its row is still Go; verifying and selecting this same target.')
        if self.held_joystick:self.held_joystick.release()
        was_in_combat=self.in_combat
        self.in_combat=False
        try:self.start_encounter(index,require_quiet=True)
        finally:self.in_combat=was_in_combat
        raise RunError(f'Boss {index+1}: approach combat ended; refreshing this same boss monitoring.')

    def position_screen(self):
        """Read lossless pixels without Android's slow PNG compression."""
        was_in_combat=self.in_combat
        try:
            self.in_combat=False
            return self.screen(raw=True)
        finally:self.in_combat=was_in_combat

    def approach_with_revival(self,index):
        """A death during optional travel resumes that stage before another Go."""
        if getattr(self,'defeat_pending',False):
            self.revive_character()
            self.restore_boss_panel()
            self.defeat_pending=False
            self.log(f'Boss {index+1}: revived; retrying the same optional mob approach.')
        return self.clear_approach(index)

    def clear_approach(self,index):
        """Move to a saved/route-derived staging point, then wait for mobs.

        Optional and independent of damage avoidance. Never labels an unknown
        encounter clear, and never toggles either Auto button.
        """
        import numpy as np
        from .preclear import encounter_point,MobClearance,enemy_bars,mob_target_bar,staging_point,near_staging,GoApproach,TravelProgress,clearance_timing
        from .leader import LeaderPosition,read_coordinates
        from .joystick import joystick_center
        from .positions import waypoint,grid_route,map_key
        from .avoidance import DodgePlan
        point=encounter_point(self.cfg,index)
        overrides=self.cfg.get('mob_stops',{}).get(map_key(self.cfg),{})
        if str(index) in overrides and overrides[str(index)] is None:
            self.log(f'Boss {index+1}: saved preference skips mob clearing; going straight to boss.')
            return False
        checkpoint=overrides.get(str(index))
        nav=navigator_for_config(dict(self.cfg,avoidance_mode='Preview')) if point is not None or checkpoint is not None else None
        if nav is None:
            self.log(f'Boss {index+1}: mob clearing skipped; no verified map/encounter landmark is available.')
            return False
        settle,quiet=clearance_timing(self.cfg,index)
        state=MobClearance(point if point is not None else [0,0],max(6,min(25,self.cfg.get('clear_mobs_distance',12)))*60,settle=settle,quiet=quiet)
        # Travel gestures and map analysis can span more than half a second.
        # Combat keeps its stricter default; staging still requires fresh map
        # evidence, plausible speed and agreement before initial movement.
        leader=LeaderPosition(max_gap=1.5);started=self.control.active_time();last_notice=-float('inf')
        last_status=-float('inf');last_reason=None;last_travel_log=-float('inf')
        self.emit('stage',f'Approaching mob-clearing stop for boss {index+1}')
        self.log(f'Boss {index+1}: moving to saved mob stop {checkpoint}.' if checkpoint else
                 f'Boss {index+1}: choosing a route point {state.distance/60:g} cells before the recorded encounter landmark (experimental).')
        planned=False;go_started=False;go_travel=False;last_go_position=None
        go_approach=GoApproach()
        position_lost_at=None;lossless_position=False;movement_wait_since=None
        acquire_position=False;acquisition_stopped=False;preclear_boss_since=None;preclear_boss_deadline=None

        def combat_handoff(frame):
            nonlocal preclear_boss_since,preclear_boss_deadline,go_started
            if not boss_bar(frame):return False
            # Only finish an already verified short approach. Preclear has no
            # warning worker; distant or uncertain travel must yield to combat.
            if checkpoint is None or state.stopped_at is not None:return True
            go_started=True
            if preclear_boss_since is None:
                preclear_boss_since=self.control.active_time()
                preclear_boss_deadline=time.monotonic()+3
                self.log(f'Boss {index+1}: boss combat appeared before the saved stop; only a verified nearby approach may finish within 3 seconds.')
            if go_travel or not planned or time.monotonic()>=preclear_boss_deadline:return True
            from .avoidance import warning_regions,warning_observation_mask
            panel=None if self.panel_policy.hidden else self.cfg['panel']
            # This is a conservative handoff veto, not warning confirmation or
            # permission to steer. Full temporal observation starts in combat.
            return bool(warning_regions(frame,warning_observation_mask(frame.size,panel)).any())

        def end_for_combat(frame,captured):
            # Cancel native/manual Go once where the current joystick is fresh;
            # never wait here to acquire pixels while boss combat is underway.
            if go_travel or not planned:
                center=joystick_center(frame)
                self.control.check()
                if center is not None and 0<=time.monotonic()-captured<=.4:
                    factor=self.native_size[0]/780
                    if self.held_joystick:
                        from .capture import InputNotReady
                        contact=tuple(float(v)*factor for v in center)
                        try:self.held_joystick.steer(contact,contact,captured,'preclear')
                        except InputNotReady:self.held_joystick.release()
                    else:self.adb.swipe(*(float(v)*factor for v in (*center,*center)),100)
            self.log(f'Boss {index+1}: boss combat takes priority over the optional mob stop; checking the fight without another Go or claiming clearance.')
            return ApproachCombat(index)

        travel_progress=TravelProgress()
        from .steering import TravelScenery
        travel_scenery=TravelScenery()
        try:
            self.in_combat=True
            if hasattr(self.adb,'start_capture'):
                factory=getattr(self.adb,'start_travel_capture',self.adb.start_capture)
                self.live_capture=factory(self.native_size);self.last_video_frame=0.
                if getattr(self.live_capture,'joystick',False) is True:
                    from .held_joystick import HeldJoystick
                    self.held_joystick=HeldJoystick(self.live_capture,self.control)
            while True:
                # Initial map recovery must not leave Go travel on slow ADB
                # captures. Its coordinate-loss branch requests lossless pixels
                # only when the current video digits actually become unreadable.
                image=self.position_screen() if lossless_position and not go_travel else self.screen()
                self.check_defeat(image,index)
                self.ensure_combat_screen(image)
                now=self.control.active_time()
                if combat_handoff(image):
                    return end_for_combat(image,self.capture_started)
                if not self.panel_policy.hidden:
                    if self.toggle_boss_panel(image,'collapse'):
                        leader=LeaderPosition(max_gap=1.5);continue
                panel=None if self.panel_policy.hidden else self.cfg['panel']
                if go_travel:
                    if acquire_position and now-position_lost_at>=15:
                        self.log(f'Boss {index+1}: no fresh joystick stop was available to acquire position; mob clearance unverified.')
                        return False
                    # Let the game's pathfinder handle long travel. The minimap
                    # remains readable without matching moving scenery, and a
                    # stationary joystick press can cancel Go without a route.
                    cell=read_coordinates(image)
                    world_cell=np.array(cell)*60+30 if cell is not None else None
                    close=world_cell is not None and state.hold is not None and go_approach.near(world_cell,self.capture_started,state.hold,point)
                    if cell is not None:
                        last_go_position=now
                        if not acquire_position:position_lost_at=None
                    lost=last_go_position is not None and now-last_go_position>1.2
                    if lost and not close and not acquire_position and preclear_boss_since is None:
                        # Compression can briefly hide small minimap digits.
                        # Check a lossless reading before interrupting Go far
                        # from the stop; invalid readings still cancel travel.
                        image=self.position_screen()
                        self.check_defeat(image,index)
                        self.ensure_combat_screen(image)
                        if combat_handoff(image):return end_for_combat(image,self.capture_started)
                        cell=read_coordinates(image)
                        if cell is not None:
                            now=self.control.active_time()
                            world_cell=np.array(cell)*60+30
                            close=go_approach.near(world_cell,self.capture_started,state.hold,point)
                            last_go_position=now;lost=False;position_lost_at=None
                    if not close and not lost and not acquire_position and preclear_boss_since is None:
                        self.control.wait(.05);continue
                    # Stopping Go needs the current joystick, not another slow
                    # scenery match. Refresh a delayed screen from live video.
                    if time.monotonic()-self.capture_started>.6 and self.live_capture:
                        frame=self.live_capture.latest(after=self.capture_started)
                        if frame is not None:
                            raw,self.capture_started=frame
                            image=normalized(raw)
                            self.check_defeat(image,index)
                            self.ensure_combat_screen(image)
                    center=joystick_center(image)
                    self.control.check()
                    if center is not None and time.monotonic()-self.capture_started<=.9:
                        factor=self.native_size[0]/780
                        if self.held_joystick:
                            from .capture import InputNotReady
                            contact=tuple(float(v)*factor for v in center)
                            try:sent=self.held_joystick.steer(contact,contact,self.capture_started,'preclear')
                            except InputNotReady:
                                self.held_joystick.release();sent=False
                            if not sent:
                                self.control.wait(.05);continue
                        else:self.adb.swipe(*(float(v)*factor for v in (*center,*center)),625)
                        self.control.check();go_travel=False
                        leader=LeaderPosition(max_gap=1.5)
                        self.log(f'Boss {index+1}: stopped existing navigation to acquire a stable mob-stop position.' if acquire_position else
                                 f'Boss {index+1}: stopped Go for the verified approach to the saved stop during combat.' if preclear_boss_since is not None else
                                 f'Boss {index+1}: stopped Go near the mob stop; using joystick for the final approach.' if close else
                                 f'Boss {index+1}: stopped Go because minimap coordinates became unreadable; reacquiring position before steering.')
                        if acquire_position:acquisition_stopped=True;acquire_position=False
                    elif now-last_status>=5:
                        self.log('Mob stop: waiting for a fresh visible joystick to interrupt Go; retrying automatically.')
                        last_status=now
                    self.control.wait(.05);continue
                view=travel_scenery.locate(image,nav,self.capture_started,panel)
                refreshed_position=False
                # A lossless capture/global map match can take longer than the
                # joystick's 400ms deadline. Register newer video against that
                # reference; never relabel old pixels with a fresh timestamp.
                if view is not None and self.held_joystick and self.live_capture and time.monotonic()-self.capture_started>.25:
                    video=self.live_capture.latest(after=self.capture_started,max_age=.2)
                    if video is not None:
                        native,captured=video
                        if native.size!=self.native_size:
                            raise SetupError('LDPlayer resolution changed during the mob approach.')
                        fresh=normalized(native)
                        self.check_defeat(fresh,index)
                        old_hidden=self.panel_policy.hidden
                        self.ensure_combat_screen(fresh)
                        if old_hidden!=self.panel_policy.hidden:
                            self.held_joystick.release();continue
                        if combat_handoff(fresh):
                            return end_for_combat(fresh,captured)
                        from .steering import refresh_travel_view
                        current=refresh_travel_view(image,view,self.capture_started,fresh,captured,panel)
                        if current is not None:
                            image,view=fresh,current
                            refreshed_position=True
                            self.capture_started=captured;self.last_image=fresh
                            self.last_video_frame=max(self.last_video_frame,captured)
                            travel_scenery.refreshed(fresh,current,captured)
                        else:
                            self.held_joystick.release()
                            view=None
                anchor=leader.locate(image,view,self.capture_started) if view is not None else None
                world=view.screen_to_map@np.array([*anchor,1.]) if anchor is not None else None
                if preclear_boss_since is not None and (world is None or state.hold is None or
                        np.linalg.norm(world-state.hold)>300 or time.monotonic()>=preclear_boss_deadline):
                    return end_for_combat(image,self.capture_started)
                reason=('waiting for visible scenery to match the dungeon map' if view is None else
                        'waiting for readable, consistent minimap coordinates on matched walkable ground' if anchor is None else None)
                if world is None:
                    if self.held_joystick:self.held_joystick.release()
                    if position_lost_at is None:position_lost_at=now
                    if now-position_lost_at>=15:
                        self.log(f'Boss {index+1}: mob-stop position still unverified after fresh screenshots; skipping this optional stop and continuing with Go. Mob clearance unverified.')
                        return False
                    if (lossless_position and not planned and not go_started and
                            checkpoint is not None and preclear_boss_since is None):
                        target=staging_point(nav,checkpoint)
                        cell=read_coordinates(image)
                        # Go is selected by its verified row, not by guessed map
                        # coordinates. It can leave a starting tile whose digit
                        # label is unreadable. A readable nearby stop must still
                        # await position verification instead of Go overshoot.
                        if target is not None and (cell is None or not near_staging(np.array(cell)*60+30,target,point)):
                            self.restore_boss_panel()
                            if self.start_encounter(index) is None:return False
                            state.travel_to(target);planned=True;go_started=True
                            go_travel=True;last_go_position=self.control.active_time()
                            lossless_position=False
                            self.log(f'Boss {index+1}: initial position remains unreadable; verified Go is approaching the saved stop under minimap checks.')
                            continue
                    if now-position_lost_at>=2 and not planned and not acquisition_stopped:
                        # A manual Go can already be moving when this stage
                        # begins. Initial leader agreement needs stationary
                        # coordinates. One fresh centered contact can stop that
                        # navigation without guessing any movement direction.
                        acquire_position=True;go_travel=True
                        continue
                    if now-position_lost_at>=2 and not lossless_position:
                        lossless_position=True;leader=LeaderPosition(max_gap=1.5)
                        self.log(f'Boss {index+1}: video position unreadable; checking fresh lossless screenshots for the mob stop.')
                        continue
                else:
                    position_lost_at=None
                    if lossless_position and refreshed_position:
                        lossless_position=False
                        self.log(f'Boss {index+1}: current video coordinates recovered; resuming the live mob approach.')
                if world is not None and not planned:
                    if checkpoint is not None:
                        target=staging_point(nav,checkpoint)
                        if target is None:
                            self.log(f'Boss {index+1}: saved mob stop has no mapped walkable ground; skipping this optional stop. Mob clearance unverified.')
                            return False
                        route=grid_route(nav,world,target)
                        if route is None:
                            self.log(f'Boss {index+1}: saved mob stop has no verified route; continuing with Go. Mob clearance unverified.')
                            return False
                    else:
                        destination=staging_point(nav,((point-30)/60).tolist())
                        route=grid_route(nav,world,destination) if destination is not None else None
                        if route is None:
                            self.log(f'Boss {index+1}: optional mob stop has no verified approach route; continuing with Go. Mob clearance unverified.')
                            return False
                        candidates=[]
                        for candidate in route:
                            if np.linalg.norm(np.array(candidate)-point)<state.distance:break
                            candidates.append(candidate)
                        if not candidates:
                            self.log(f'Boss {index+1}: already inside the approach margin; mob clearance unverified.')
                            return False
                        target=candidates[-1]
                    state.travel_to(target);planned=True
                if (preclear_boss_since is not None and world is not None and planned and
                        np.linalg.norm(world-state.hold)<=75):
                    self.log(f'Boss {index+1}: reached the mob stop during boss combat; handing off to the fight without another Go.')
                    return ApproachCombat(index)
                if world is not None and planned and not go_started:
                    go_started=True
                    if not near_staging(world,state.hold,point):
                        self.restore_boss_panel()
                        if self.start_encounter(index) is None:return False
                        go_travel=True;last_go_position=self.control.active_time()
                        self.emit('stage',f'Following Go toward the mob stop for boss {index+1}')
                        self.log(f'Boss {index+1}: Go handles the approach; joystick takes over near the mob stop.')
                        continue
                bar_details={}
                enemies=enemy_bars(image,panel,details=bar_details)
                mob_target=mob_target_bar(image)
                phase=state.update(world,now,enemies or mob_target)
                gathering=phase=='settle' and state.gathering(now) and self.held_joystick is not None
                if phase not in ('stop','return') and not gathering:
                    # Fighting/settling intentionally requires no contact. A
                    # rejected final gathering input cannot time out a later
                    # independently verified correction after a long quiet lull.
                    movement_wait_since=None
                if self.held_joystick and phase not in ('stop','return') and not gathering:
                    self.held_joystick.release()
                if phase in ('settle','fight') and world is not None and now-last_status>=5:
                    self.log(f"Mob stop: waiting for trailing mobs; {enemies} enemy bar(s), "
                             f"compact mob target {'visible' if mob_target else 'absent'}, "
                             f"{bar_details.get('friendly_pets',0)} recognized pet bar(s) ignored.")
                    last_status=now
                if phase=='too-close':
                    self.log(f'Boss {index+1}: already inside the approach margin; no safe earlier stopping point was observed. Mob clearance unverified.')
                    return False
                if phase=='cleared':
                    self.log(f'Boss {index+1}: no mob target or enemy bars seen during {state.quiet:g} seconds of continuous checks; continuing to boss. Hidden enemies remain unverified.')
                    return True
                if (phase in ('stop','return') or gathering) and anchor is not None:
                    if phase=='return' and travel_progress.stalled(world,state.hold,now):
                        self.log(f'Boss {index+1}: optional mob stop made no position progress for 15 seconds; continuing with Go. Mob clearance unverified.')
                        return False
                    if movement_wait_since is None:movement_wait_since=now
                    if now-movement_wait_since>=15:
                        self.log(f'Boss {index+1}: no fresh verified joystick input for the optional mob stop; continuing with Go. Mob clearance unverified.')
                        return False
                    danger=np.zeros((image.height,image.width),np.uint8)
                    plan=DodgePlan('candidate',danger,anchor,mapped_ground=view.walkable,screen_to_map=view.screen_to_map,purpose='preclear')
                    result=waypoint(image,plan,view,nav,state.hold,panel,danger,joystick=True) if phase=='return' else None
                    gesture=None
                    origin=self.active_joystick_origin()
                    if result:
                        plan.destination,plan.clickable_ground=result
                        gesture=escape_gesture(image,plan,held_origin=origin)
                    if phase=='stop' or gathering:
                        center=origin or joystick_center(image)
                        # A stationary joystick hold cancels navigation without
                        # selecting an actor or sending a ground tap.
                        if center is not None:gesture=(*center,*center,625)
                    if gesture is None:
                        if self.held_joystick:self.held_joystick.release()
                        reason=('waiting for a visible walkable waypoint toward the mob stop' if not result and phase!='stop' else
                                'waiting for the visible joystick and a straight walkable route')
                    if gesture and now-state.last_input>=.08:
                        if self.control.paused.is_set():self.control.check();leader=LeaderPosition(max_gap=1.5);continue
                        self.control.check()
                        if preclear_boss_deadline is not None and time.monotonic()>=preclear_boss_deadline:
                            return end_for_combat(image,self.capture_started)
                        if time.monotonic()-self.capture_started<=.9:
                            x1,y1,x2,y2,ms=gesture;factor=self.native_size[0]/780
                            if self.held_joystick:
                                from .capture import InputNotReady
                                try:sent=self.held_joystick.steer((x1*factor,y1*factor),(x2*factor,y2*factor),self.capture_started,'preclear',
                                    expected_origin=tuple(v*factor for v in origin) if origin else None,
                                    max_hold_seconds=ms/1000 if (x1,y1)!=(x2,y2) else None,
                                    not_after=preclear_boss_deadline)
                                except InputNotReady:
                                    self.held_joystick.release();sent=False
                                if not sent:
                                    self.control.wait(.05);continue
                            else:
                                if preclear_boss_deadline is not None:
                                    ms=min(ms,int((preclear_boss_deadline-time.monotonic())*1000))
                                    if ms<100:return end_for_combat(image,self.capture_started)
                                self.adb.swipe(x1*factor,y1*factor,x2*factor,y2*factor,ms)
                            movement_wait_since=None
                            self.control.check();state.last_input=self.control.active_time()
                            if phase=='return' and state.last_input-last_travel_log>=5:
                                cell=((world-30)/nav.cell_size).round(1).tolist()
                                self.log(f'Mob stop: steering from minimap {cell} toward the saved stop.')
                                last_travel_log=state.last_input
                            if phase=='stop':
                                state.input_stopped(self.control.active_time())
                                self.emit('stage',f'Clearing trailing mobs before boss {index+1}')
                                self.log(f'Boss {index+1}: reached the mob stop; gathering briefly, then releasing movement to fight trailing mobs. Auto controls unchanged.')
                                if state.settle>8:
                                    self.log(f'Boss {index+1}: allowing at least {state.settle:g} seconds for the late pack, then requiring {state.quiet:g} seconds of continuous quiet checks.')
                        else:reason='waiting for a fresh movement frame after map analysis'
                if reason and now-last_status>=5:
                    self.log(f'Mob stop: {reason}; retrying automatically.')
                    last_reason=reason;last_status=now
                elif reason is None:last_reason=None
                if phase not in ('stop','return'):travel_progress.reset()
                if now-started>120 and now-last_notice>30:
                    self.log('Still checking mobs/position; not treating a timeout as defeated enemies. F9 stops the run.')
                    last_notice=now
                self.control.wait(.05)
        finally:
            self.in_combat=False
            if self.held_joystick:self.held_joystick.close();self.held_joystick=None
            if self.live_capture:self.live_capture.close();self.live_capture=None

    def run(self):
        completed = 0
        while self.cfg["runs"] == 0 or completed < self.cfg["runs"]:
            self.control.check_boundary()
            self.reward_catalog_id=self.cfg.get('catalog_id')
            self.reward_mode_confirmed=False
            self.reward_policy=None
            self.reward_mode_unknown_logged=False
            self.solo_loot_progress={}
            self.log(f"Dungeon {completed+1}: finding the first unfinished boss.")
            if self.skull_order:
                self.recover(self.begin_ordered_list)
            self.recover(self.verify_reward_mode)
            for index in range(self.cfg["bosses"]):
                alive_before_approach=False
                self.approach_combat_index=None
                self.emit('stage',f'Finding boss {index+1}/{self.cfg["bosses"]}')
                if self.cfg.get('clear_mobs'):
                    kind,_=self.recover(lambda:self.seek_ordered(index) if self.skull_order else self.seek(index))
                    if kind=='skull':
                        # seek already verified this skull on two stable frames.
                        # Do not seek it a second time through start_encounter;
                        # restarting mid-dungeon otherwise repeats list sweeps.
                        self.log(f'Boss {index+1}: already defeated; continuing to the next boss.')
                        continue
                    alive_before_approach=True
                    approach=self.recover(lambda:self.approach_with_revival(index))
                    hit=self.recover(lambda:self.start_after_approach(index,approach))
                else:hit=self.recover(lambda:self.start_encounter(index))
                if hit is None:
                    if alive_before_approach:
                        self.log(f'Boss {index+1}: defeated during the approach; checking its rewards before continuing.')
                        if self.solo_rewards(verify=True):
                            self.recover(lambda:self.collect_solo_chest(index))
                        continue
                    self.log(f'Boss {index+1}: already defeated; continuing to the next boss.')
                    continue
                self.control.wait(.1 if self.avoidance_mode!='Off' else 2)
                self.emit('stage',f'Fighting boss {index+1}/{self.cfg["bosses"]}')
                self.recover(lambda: self.wait_for_boss(index, hit))
                if self.solo_rewards(verify=True):
                    self.recover(lambda:self.collect_solo_chest(index))
            completed += 1
            self.emit("count", completed)
            # Loot is claimed on the final run, but never enter a surplus dungeon.
            final = (self.cfg["runs"] and completed >= self.cfg["runs"]) or self.control.finish_requested
            if self.cfg["restart"]:
                original = self.cfg["restart"]
                if final:
                    self.cfg["restart"] = original[:3]
                try:
                    self.restart()
                finally:
                    self.cfg["restart"] = original
            elif not final:
                raise RunError("Teach the restart sequence before repeating dungeons.")
            if final:
                self.control.check_boundary()
                self.log("Finished the requested dungeon count." + ("" if self.cfg["restart"] else " Reward chest was left for you."))
                return
