import struct
import time
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image,ImageDraw

from legion.adb import decode_screencap,DeviceError,LiveCapture
from legion.avoidance import (AvoidanceObserver,DodgeController,DodgePlan,world_mask,
                              warning_regions,plausible_ground,choose_destination,filled_regions,visible_map_ground)
from legion.engine import Runner,Stopped,RunError
from test_runner import config,Device,FastControl,fixture


PANEL=(10/780,790/1387,360/780,1000/1387)


def scene(shape=None,ground=(180,180,185)):
    image=Image.new('RGB',(780,1387),ground)
    draw=ImageDraw.Draw(image)
    if shape=='circle': draw.ellipse((300,620,500,820),fill=(200,80,110))
    elif shape=='triangle': draw.polygon([(270,790),(520,790),(395,575)],fill=(200,80,110))
    elif shape=='rectangle': draw.rectangle((270,645,530,780),fill=(200,80,110))
    elif shape=='small-ring': draw.ellipse((365,705,425,765),outline=(200,80,110),width=4)
    elif shape=='orange': draw.ellipse((280,620,500,840),fill=(225,85,30))
    elif shape=='ui':
        draw.rectangle((0,0,779,260),fill=(200,80,110))
        draw.rectangle((630,820,750,990),fill=(200,80,110))
        draw.rectangle((10,790,350,995),fill=(200,80,110))
    return image


class WarningTests(unittest.TestCase):
    def test_sareal_early_rim_is_visible_past_collision_boundary(self):
        from legion.navigation import navigator_for_config
        from legion.avoidance import warning_surface
        from legion.warning_scan import warning_observation_mask
        image=Image.open('tests/fixtures/sareal-edge-early-rim.png')
        nav=navigator_for_config({'catalog_id':'f1002','avoidance_mode':'Dodge'})
        view=nav.locate(image,None);self.assertIsNotNone(view)
        collision=view.walkable.copy()
        self.assertFalse(collision[810,400])
        self.assertTrue(warning_surface(collision)[810,400])
        rings=[]
        warning_regions(image,warning_observation_mask(image.size,None),view.background,
            view.walkable,early=True,rings=rings,ring_only=True,
            ring_seeds=[(416,736,r) for r in range(50,160,5)])
        self.assertTrue(any(abs(x-416)<4 and abs(y-736)<4 and 80<=r<=100 and support>=70
                            for x,y,r,support,run in rings))
        np.testing.assert_array_equal(view.walkable,collision)
        self.assertFalse(warning_surface(np.zeros_like(collision)).any())
        before=Image.open('tests/fixtures/sareal-edge-before-rim.png')
        previous=nav.locate(before,None);self.assertIsNotNone(previous)
        ordinary=[]
        warning_regions(before,warning_observation_mask(before.size,None),previous.background,
            previous.walkable,early=True,rings=ordinary,ring_only=True,
            ring_seeds=[(416,736,r) for r in range(50,160,5)])
        self.assertFalse(ordinary)

    def test_escape_requires_margin_beyond_nominal_clearance(self):
        from legion.avoidance import mapped_destination
        safe=np.ones((300,300),bool);clearance=np.full((300,300),10,np.float32)
        points=np.array([[150,260]]);distances=np.array([110])
        clearance[260,150]=160
        target,complete=mapped_destination(safe,clearance,(150,150),(),140,None,(points,distances))
        self.assertEqual(target,(150,260));self.assertFalse(complete)
        clearance[260,150]=190
        _,complete=mapped_destination(safe,clearance,(150,150),(),140,None,(points,distances))
        self.assertTrue(complete)

    def test_recorded_zarcal_target_marker_is_not_filled_warning(self):
        from legion.navigation import navigator_for_config
        image=Image.open('tests/fixtures/zarcal-target-oval.png')
        nav=navigator_for_config({'catalog_id':'f1001','avoidance_mode':'Dodge'})
        view=nav.locate(image,None);self.assertIsNotNone(view)
        partials=[]
        danger=warning_regions(image,world_mask(image.size,None),view.background,view.walkable,early=True,partials=partials)
        self.assertFalse(danger.any());self.assertFalse(partials[0].any())

    def test_target_oval_is_excluded_before_smoothing_joins_red_armour(self):
        from legion.navigation import navigator_for_config
        from legion.avoidance import target_marker_pixels
        from legion.warning_scan import warning_observation_mask
        image=Image.open('tests/fixtures/zarcal-target-oval-red-armour.png')
        view=navigator_for_config({'catalog_id':'f1001','avoidance_mode':'Dodge'}).locate(image,None)
        self.assertIsNotNone(view)
        size=(image.width//2,image.height//2)
        rgb=cv2.resize(np.asarray(image),size)
        marker=target_marker_pixels(rgb,.5)
        self.assertTrue(marker[425,240])
        rings=[]
        warning_regions(Image.fromarray(rgb),
            cv2.resize(warning_observation_mask(image.size,None),size,interpolation=cv2.INTER_NEAREST),
            cv2.resize(view.background,size),cv2.resize(view.walkable,size,interpolation=cv2.INTER_NEAREST),
            early=True,rings=rings,ring_only=True,scale=.5)
        self.assertFalse(rings)

    def test_partial_retreat_keeps_progress_instead_of_changing_direction(self):
        from legion.avoidance import mapped_destination
        safe=np.ones((300,300),bool);clearance=np.full((300,300),10,np.float32)
        anchor=(150,150);preferred=(150,260)
        points=np.array([[150,260],[30,150]]);distances=np.array([110,120])
        clearance[260,150]=100;clearance[150,30]=125
        target,complete=mapped_destination(safe,clearance,anchor,(),140,preferred,(points,distances))
        self.assertEqual(target,preferred);self.assertFalse(complete)
        clearance[150,30]=200
        target,complete=mapped_destination(safe,clearance,anchor,(),140,preferred,(points,distances))
        self.assertEqual(target,preferred);self.assertFalse(complete)
        safe[260,150]=False
        target,_=mapped_destination(safe,clearance,anchor,(),140,preferred,(points,distances))
        self.assertEqual(target,(30,150))

    def test_large_flashing_outline_detected_before_fill(self):
        for kind in ('circle','triangle','rectangle'):
            image=scene();draw=ImageDraw.Draw(image)
            if kind=='circle':draw.ellipse((370,600,590,820),outline=(250,105,110),width=4)
            elif kind=='triangle':draw.polygon([(370,820),(590,820),(480,600)],outline=(250,105,110),width=4)
            else:draw.rectangle((370,600,590,820),outline=(250,105,110),width=4)
            allowed=world_mask(image.size,PANEL)
            self.assertEqual(np.count_nonzero(warning_regions(image,allowed)),0)
            self.assertGreater(np.count_nonzero(warning_regions(image,allowed,early=True)),10000)

    def test_permanent_target_ring_and_open_attack_arc_are_not_early_warning(self):
        for box,arc in [((365,705,495,765),False),((370,600,590,820),True)]:
            image=scene();draw=ImageDraw.Draw(image)
            if arc:draw.arc(box,30,200,fill=(250,105,110),width=4)
            else:draw.ellipse(box,outline=(250,105,110),width=4)
            self.assertEqual(np.count_nonzero(warning_regions(image,world_mask(image.size,PANEL),early=True)),0)

    def test_cropped_analysis_matches_full_frame_at_ui_boundaries(self):
        image=scene('circle');allowed=world_mask(image.size,PANEL)
        background=np.asarray(scene())
        cropped=warning_regions(image,allowed,background,allowed,early=True)
        clickable=visible_map_ground(image,background,allowed)
        with patch('legion.avoidance.analysis_box',return_value=None):
            np.testing.assert_array_equal(cropped,warning_regions(image,allowed,background,allowed,early=True))
            np.testing.assert_array_equal(clickable,visible_map_ground(image,background,allowed))

    def test_escape_direction_preference_preserves_verified_ground_checks(self):
        image=scene('circle');allowed=world_mask(image.size,PANEL)
        danger=warning_regions(image,allowed);walkable=np.full_like(allowed,255)
        target,_=choose_destination(image,allowed,danger,(390,735),mapped_ground=walkable,
            clickable_ground=allowed,preferred=(390,440))
        self.assertIsNotNone(target);self.assertLess(target[1],600)
        target,_=choose_destination(image,allowed,danger,(390,735),mapped_ground=walkable,
            clickable_ground=np.zeros_like(allowed),preferred=(390,440))
        self.assertIsNone(target)

    def test_existing_escape_target_is_kept_instead_of_a_shorter_return_click(self):
        image=scene('circle');allowed=world_mask(image.size,None)
        danger=warning_regions(image,allowed);walkable=np.full_like(allowed,255)
        preferred=(437,420)  # Deliberately not on the sampled ray grid.
        target,clear=choose_destination(image,allowed,danger,(390,735),mapped_ground=walkable,
            clickable_ground=allowed,preferred=preferred)
        self.assertEqual(target,preferred);self.assertTrue(clear)
        # Covering the point or blocking its route invalidates that preference.
        for block_route in (False,True):
            ground=walkable.copy();clickable=allowed.copy()
            if block_route:ground[540:560,410:430]=0
            else:clickable[420,437]=0
            target,_=choose_destination(image,allowed,danger,(390,735),mapped_ground=ground,
                clickable_ground=clickable,preferred=preferred)
            self.assertNotEqual(target,preferred)

    def test_growing_danger_can_replace_an_unsafe_preferred_destination(self):
        image=scene();allowed=world_mask(image.size,None);danger=np.zeros_like(allowed)
        danger[400:450,420:460]=255
        target,_=choose_destination(image,allowed,danger,(390,735),mapped_ground=np.full_like(allowed,255),
            clickable_ground=allowed,preferred=(437,420))
        self.assertIsNotNone(target);self.assertNotEqual(target,(437,420))

    def test_retreat_preference_survives_two_seconds_and_reprojects_with_camera(self):
        from legion.navigation import MapView
        image=scene();allowed=world_mask(image.size,None);raw=np.zeros_like(allowed)
        raw[690:770,350:430]=255
        observer=AvoidanceObserver(None)
        ground=np.full_like(allowed,255)
        view=MapView(np.float64([[1,0,0],[0,1,0]]),ground,30,0,np.asarray(image))
        with patch('legion.avoidance.choose_destination',return_value=((437,420),True)):
            observer.update(image,10,fast_warning=raw,map_view=view,raw_warning=raw,map_managed=True)
        # A camera shift changes the screen click, but not the map destination.
        view.screen_to_map[0,2]=20
        with patch('legion.avoidance.choose_destination',return_value=((417,420),True)) as planner:
            observer.update(image,12.6,fast_warning=raw,map_view=view,raw_warning=raw,map_managed=True)
            np.testing.assert_allclose(planner.call_args.args[8],(417,420))
        np.testing.assert_allclose(observer.escape_world,(437,420))
        observer.update(image,14,raw_warning=np.zeros_like(raw),map_view=view,map_managed=True)
        np.testing.assert_allclose(observer.escape_world,(437,420))
        observer.update(image,19,raw_warning=np.zeros_like(raw),map_view=view,map_managed=True)
        self.assertIsNone(observer.escape_world)

    def test_occluded_live_warning_is_kept_but_sparse_attack_slash_is_not(self):
        partial=np.asarray(fixture('algar-partial-mask').convert('L'))
        slash=np.asarray(fixture('algar-slash-mask').convert('L'))
        allowed=np.full_like(partial,255);allowed[60:,:10]=0
        self.assertGreater(np.count_nonzero(filled_regions(partial,allowed,allow_clipped=True)),2500)
        self.assertEqual(np.count_nonzero(filled_regions(partial,np.full_like(partial,255),allow_clipped=True)),0)
        self.assertEqual(np.count_nonzero(filled_regions(slash,np.full_like(slash,255),allow_clipped=True)),0)
        shield=np.asarray(fixture('korsen-shield-mask').convert('L'))
        allowed=np.full_like(shield,255);allowed[:21,50:]=0
        self.assertEqual(np.count_nonzero(filled_regions(shield,allowed,allow_clipped=True)),0)

    def test_character_over_walkable_ground_is_not_a_click_target(self):
        background=np.asarray(scene()).copy()
        image=scene();ImageDraw.Draw(image).rectangle((140,420,240,570),fill=(25,80,200))
        allowed=world_mask(image.size,PANEL)
        click_ground=visible_map_ground(image,background,allowed)
        self.assertEqual(click_ground[500,180],0)
        self.assertEqual(click_ground[500,300],255)
        # A narrow ground-coloured hole in the actor is insufficient for a click.
        ImageDraw.Draw(image).rectangle((178,493,184,499),fill=(180,180,185))
        self.assertEqual(visible_map_ground(image,background,allowed)[496,181],0)

    def test_planner_requires_visible_ground_even_on_walkable_cells(self):
        image=scene('circle');allowed=world_mask(image.size,PANEL)
        danger=warning_regions(image,allowed)
        walkable=np.full_like(allowed,255)
        target,_=choose_destination(image,allowed,danger,(390,735),mapped_ground=walkable,
                                   clickable_ground=np.zeros_like(allowed))
        self.assertIsNone(target)

    def test_circle_triangle_and_rectangle_trigger_on_first_onset(self):
        for shape in ('circle','triangle','rectangle'):
            observer=AvoidanceObserver(PANEL)
            self.assertEqual(observer.update(scene(),0).state,'clear')
            plan=observer.update(scene(shape),.6)
            self.assertIn(plan.state,('candidate','blocked'),shape)

    def test_small_target_ring_scenery_and_ui_are_ignored(self):
        for shape in ('small-ring','orange','ui'):
            observer=AvoidanceObserver(PANEL)
            observer.update(scene(),0)
            self.assertEqual(observer.update(scene(shape),.6).state,'clear',shape)

    def test_faint_warning_detected_before_solid_red(self):
        image=scene();ImageDraw.Draw(image).ellipse((300,620,500,820),fill=(180,150,158))
        observer=AvoidanceObserver(PANEL); observer.update(scene(),0)
        self.assertIn(observer.update(image,.6).state,('candidate','blocked'))

    def test_faint_red_fill_over_yellow_ground_is_detected_before_strong_fill(self):
        image=scene(ground=(237,182,96));normal=np.asarray(image).copy()
        ImageDraw.Draw(image).ellipse((300,620,510,830),fill=(235,160,90))
        allowed=world_mask(image.size,PANEL)
        self.assertEqual(np.count_nonzero(warning_regions(image,allowed,normal,allowed)),0)
        self.assertGreater(np.count_nonzero(warning_regions(image,allowed,normal,allowed,early=True)),2500)

    def test_golden_fire_and_dark_shadow_are_not_early_red_warnings(self):
        normal=np.full((1387,780,3),(220,210,195),np.uint8)
        for colour in [(240,130,15),(150,145,130)]:
            image=scene(ground=(220,210,195))
            ImageDraw.Draw(image).ellipse((300,620,510,830),fill=colour)
            allowed=world_mask(image.size,PANEL)
            self.assertEqual(np.count_nonzero(warning_regions(image,allowed,normal,allowed,early=True)),0)

    def test_stale_previous_frame_cannot_confirm_warning(self):
        observer=AvoidanceObserver(PANEL);observer.update(scene(),0)
        self.assertEqual(observer.update(scene('circle'),3).state,'checking')

    def test_flash_off_holds_warning_without_reusing_destination(self):
        observer=AvoidanceObserver(PANEL);observer.update(scene(),0)
        observer.update(scene('circle'),.2)
        plan=observer.update(scene(),.4)
        self.assertEqual(plan.state,'holding');self.assertIsNone(plan.destination)

    def test_far_away_healer_does_not_hide_threatened_ally(self):
        image=scene('circle');draw=ImageDraw.Draw(image)
        # Friendly green health bar: feet estimated 170 px below it.
        draw.rectangle((348,567,427,578),fill=(0,0,0))
        draw.rectangle((350,570,425,575),fill=(40,230,60))
        observer=AvoidanceObserver(PANEL,anchor=(.5,.34),party_radius=100)
        observer.update(scene(),0)
        plan=observer.update(image,.4)
        self.assertIn(plan.state,('candidate','blocked'))
        self.assertTrue(plan.party)

    def test_all_five_projected_positions_need_clearance(self):
        image=scene('circle');allowed=world_mask(image.size,PANEL)
        raw=warning_regions(image,allowed)
        danger=(cv2.distanceTransform((raw==0).astype(np.uint8),cv2.DIST_L2,5)<=90).astype(np.uint8)*255
        anchor=(390,735);party=((390,735),(340,680),(380,650),(450,710),(430,790))
        point,whole=choose_destination(image,allowed,danger,anchor,party,140)
        self.assertIsNotNone(point);self.assertTrue(whole)
        clearance=cv2.distanceTransform((danger==0).astype(np.uint8),cv2.DIST_L2,5)
        self.assertGreaterEqual(clearance[point[1],point[0]],140)
        for x,y in party:
            self.assertGreaterEqual(clearance[y+point[1]-anchor[1],x+point[0]-anchor[0]],35)

    def test_water_is_not_a_destination(self):
        observer=AvoidanceObserver(PANEL)
        observer.update(scene(ground=(15,175,150)),0)
        plan=observer.update(scene('circle',ground=(15,175,150)),.4)
        self.assertEqual(plan.state,'blocked');self.assertIsNone(plan.destination)


class InputTests(unittest.TestCase):
    def test_controller_rejects_character_occluded_destination(self):
        image,plan=self.plan()
        plan.clickable_ground=np.zeros((image.height,image.width),np.uint8)
        self.assertEqual(DodgeController(PANEL).points(image,plan,1,.9),[])

    def plan(self):
        observer=AvoidanceObserver(PANEL);observer.update(scene(),0)
        image=scene('circle');return image,observer.update(image,.4)

    def test_stale_plan_and_auto_button_never_receive_clicks(self):
        image,plan=self.plan();controller=DodgeController(PANEL)
        self.assertEqual(controller.points(image,plan,2,0),[])
        plan.destination=(675,875)
        self.assertEqual(controller.points(image,plan,2,1.9),[])

    def test_cooldown_retries_and_episode_limit(self):
        image,plan=self.plan();controller=DodgeController(PANEL)
        self.assertEqual(len(controller.points(image,plan,1,.9)),2)
        self.assertEqual(controller.points(image,plan,1.2,1.1),[])
        for now in range(2,9):self.assertEqual(len(controller.points(image,plan,now,now-.1)),2)
        self.assertEqual(controller.points(image,plan,9,8.9),[])

    def test_return_position_has_separate_movement_budget(self):
        image,plan=self.plan();controller=DodgeController(PANEL)
        for now in range(1,9):self.assertEqual(len(controller.points(image,plan,now,now-.1)),2)
        plan.purpose='fight'
        self.assertEqual(len(controller.points(image,plan,9,8.9)),2)

    def test_preview_never_sends_input(self):
        image,plan=self.plan();cfg=config();cfg['avoidance_mode']='Preview'
        device=Device([image]);runner=Runner(device,cfg,FastControl())
        runner.ensure_dungeon_screen=lambda im:None
        runner.avoidance.update=lambda *args:plan
        runner.observe_warning(image)
        self.assertEqual(device.taps,[])
        self.assertEqual(runner.panel_policy.reopen_after,-float('inf'))

    def test_stop_between_ground_taps_prevents_second_tap(self):
        image,plan=self.plan();cfg=config();cfg['avoidance_mode']='Dodge'
        control=FastControl();device=Device([image]);runner=Runner(device,cfg,control)
        runner.native_size=image.size;runner.capture_started=time.monotonic()
        runner.ensure_dungeon_screen=lambda im:None
        runner.avoidance.update=lambda *args:plan
        def tap(x,y):device.taps.append((x,y));control.stop.set()
        device.tap=tap
        with self.assertRaises(Stopped):runner.observe_warning(image)
        self.assertEqual(len(device.taps),1)
        self.assertGreater(runner.panel_policy.reopen_after,time.monotonic()+2.5)

    def test_menu_blocks_avoidance_taps(self):
        cfg=config();cfg['avoidance_mode']='Dodge';device=Device([scene()])
        runner=Runner(device,cfg,FastControl())
        with self.assertRaises(RunError):runner.observe_warning(scene())
        self.assertEqual(device.taps,[])

    def test_confirmed_defeat_never_dodges(self):
        cfg=config();cfg['avoidance_mode']='Dodge'
        device=Device([fixture('last-dead')]);runner=Runner(device,cfg,FastControl())
        runner.wait_for_boss(7,None)
        self.assertEqual(device.taps,[]);self.assertFalse(runner.in_combat)

    def test_timed_wait_still_observes_before_timer_expires(self):
        cfg=config();cfg.update(avoidance_mode='Preview',mode='Per-boss timers')
        cfg['waits'][7]=[1,1]
        device=Device([fixture('last-alive'),fixture('last-dead')])
        control=FastControl();ticks=iter([0,.1,.2,.3,1.1,1.2,1.3,1.4])
        control.active_time=lambda:next(ticks,2)
        runner=Runner(device,cfg,control);seen=[]
        runner.observe_warning=lambda im:seen.append(im)
        runner.wait_for_boss(7,None)
        self.assertTrue(seen);self.assertEqual(device.taps,[])


class RawCaptureTests(unittest.TestCase):
    def test_supported_android_headers_and_channels(self):
        for header in (12,16):
            for fmt,channels in [(1,4),(2,4),(3,3)]:
                raw=struct.pack('<III',2,1,fmt)+bytes(header-12)+bytes([10,20,30,255][:channels])*2
                self.assertEqual(decode_screencap(raw).getpixel((1,0)),(10,20,30))

    def test_bad_or_truncated_capture_is_rejected(self):
        for raw in (b'',struct.pack('<III',900,1600,1),struct.pack('<III',900,1600,99)):
            with self.assertRaises(DeviceError):decode_screencap(raw)


class VideoCaptureTests(unittest.TestCase):
    def test_rejects_duplicate_and_stalled_video_frames(self):
        capture=LiveCapture.__new__(LiveCapture)
        capture.lock=threading.Lock()
        capture.frame=(scene(),10.)
        with patch('legion.adb.time.monotonic',return_value=10.1):
            self.assertIsNotNone(capture.latest(after=9.))
            self.assertIsNone(capture.latest(after=10.))
        with patch('legion.adb.time.monotonic',return_value=11.):
            self.assertIsNone(capture.latest())

    def test_capture_is_closed_when_boss_wait_is_stopped(self):
        from unittest.mock import Mock
        cfg=config();cfg['avoidance_mode']='Dodge'
        device=Device([scene()]);capture=Mock()
        device.start_capture=Mock(return_value=capture)
        runner=Runner(device,cfg,FastControl())
        runner.wait_with_avoidance=Mock(side_effect=Stopped)
        with self.assertRaises(Stopped):runner.wait_for_boss(0,None)
        capture.close.assert_called_once()
        self.assertIsNone(runner.live_capture)
        self.assertFalse(runner.in_combat)

    def test_off_mode_never_starts_video_or_observer(self):
        from unittest.mock import Mock
        cfg=config();cfg['avoidance_mode']='Off'
        device=Device([fixture('last-dead')]);device.start_capture=Mock()
        runner=Runner(device,cfg,FastControl());runner.observe_warning=Mock()
        runner.wait_for_boss(7,None)
        device.start_capture.assert_not_called()
        runner.observe_warning.assert_not_called()

    def test_stalled_video_falls_back_to_current_screenshot(self):
        from unittest.mock import Mock
        cfg=config();cfg['avoidance_mode']='Dodge'
        image=fixture('last-dead');device=Device([image])
        device.screenshot_raw=Mock(return_value=image)
        runner=Runner(device,cfg,FastControl());runner.in_combat=True
        runner.live_capture=Mock();runner.live_capture.latest.return_value=None
        self.assertEqual(runner.screen().size,image.size)
        device.screenshot_raw.assert_called_once()


if __name__=='__main__':unittest.main()
