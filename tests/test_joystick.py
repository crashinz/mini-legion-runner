import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from legion.joystick import joystick_center, escape_gesture
from legion.avoidance import DodgePlan
from legion.engine import Runner, Stopped
from test_runner import config, Device, FastControl


def scene(name='live'):
    image=Image.new('RGB',(780,1387),(170,160,140))
    image.paste(Image.open(Path(__file__).parent/'fixtures'/f'joystick-{name}.png'),(300,875))
    return image


def plan(target=(500,500)):
    return DodgePlan('candidate',np.zeros((1387,780),np.uint8),(390,735),target,
                     mapped_ground=np.full((1387,780),255,np.uint8))


class JoystickTests(unittest.TestCase):
    def test_existing_contact_can_follow_fresh_route_when_warning_covers_control(self):
        blank=Image.new('RGB',(780,1387),(160,160,160))
        self.assertIsNone(escape_gesture(blank,plan()))
        self.assertIsNotNone(escape_gesture(blank,plan(),held_origin=(390,967)))
        for point in ((700,960),(390,1100),(float('nan'),967)):
            self.assertIsNone(escape_gesture(blank,plan(),held_origin=point))
        blocked=plan();blocked.mapped_ground[600:620,:]=0
        self.assertIsNone(escape_gesture(blank,blocked,held_origin=(390,967)))

    def test_escape_and_travel_holds_are_distance_bounded(self):
        far=plan((390,340));far.screen_to_map=np.float64([[1,0,0],[0,1,0]])
        self.assertEqual(escape_gesture(scene(),far)[-1],650)
        near=plan((390,635));near.screen_to_map=far.screen_to_map
        self.assertLess(escape_gesture(scene(),near)[-1],150)
        near.screen_to_map=np.float64([[float('nan'),0,0],[0,1,0]])
        self.assertIsNone(escape_gesture(scene(),near))
        far.purpose='preclear'
        self.assertEqual(escape_gesture(scene(),far)[-1],650)
        near=plan((390,635));near.screen_to_map=far.screen_to_map;near.purpose='preclear'
        self.assertLess(escape_gesture(scene(),near)[-1],150)
        far.mapped_ground[600:620,:]=0
        self.assertIsNone(escape_gesture(scene(),far))

    def test_real_control_recognized_in_both_recording_layouts(self):
        for name in ('live','recorded'):
            x,y=joystick_center(scene(name))
            self.assertLess(abs(x-390),8)
            self.assertTrue(960<=y<=975)

    def test_active_floating_joystick_keeps_its_base_as_the_input_origin(self):
        image=scene('active')
        center=joystick_center(image)
        self.assertIsNotNone(center)
        self.assertLess(np.linalg.norm(np.array(center)-[406,976]),4)
        gesture=escape_gesture(image,plan())
        self.assertEqual(gesture[:2],center)
        # The knob alone must not authorize a drag if the base is absent.
        blank=Image.new('RGB',image.size,(160,160,160))
        blank.paste(image.crop((340,942,405,1010)),(340,942))
        self.assertIsNone(joystick_center(blank))
        outer=Image.new('RGB',image.size,(160,160,160))
        ImageDraw.Draw(outer).ellipse((346,916,466,1036),outline='white',width=3)
        self.assertIsNone(joystick_center(outer))

    def test_absent_covered_displaced_or_single_ring_cannot_authorize_input(self):
        blank=Image.new('RGB',(780,1387),(160,160,160))
        self.assertIsNone(joystick_center(blank))
        one=blank.copy();ImageDraw.Draw(one).ellipse((364,939,416,991),outline='white',width=3)
        self.assertIsNone(joystick_center(one))
        covered=scene();ImageDraw.Draw(covered).rectangle((300,875,480,1075),fill='black')
        self.assertIsNone(joystick_center(covered))
        displaced=blank.copy();displaced.paste(scene().crop((300,875,480,1075)),(400,875))
        self.assertIsNone(joystick_center(displaced))

    def test_gesture_follows_route_and_stays_in_joystick_area(self):
        for target in [(500,500),(200,900),(600,735)]:
            x1,y1,x2,y2,ms=escape_gesture(scene(),plan(target))
            a=np.array(target)-[390,735];b=np.array([x2-x1,y2-y1])
            self.assertGreater(np.dot(a,b)/np.linalg.norm(a)/np.linalg.norm(b),.99)
            self.assertLessEqual(ms,300)
            self.assertTrue(296<=x2<=484 and 874<=y2<=1054)

    def test_blocked_route_unmapped_and_near_arrival_do_not_drag(self):
        p=plan();p.mapped_ground[600:620,:]=0
        self.assertIsNone(escape_gesture(scene(),p))
        p=plan();p.mapped_ground=None
        self.assertIsNone(escape_gesture(scene(),p))
        self.assertIsNone(escape_gesture(scene(),plan((395,740))))

    def runner(self):
        cfg=config();cfg.update(avoidance_mode='Dodge',avoidance_input='Joystick drag')
        image=scene();device=Device([image]);runner=Runner(device,cfg,FastControl())
        runner.native_size=(900,1600);runner.capture_started=time.monotonic()
        runner.ensure_combat_screen=lambda im:None
        runner.avoidance.update=lambda *args:plan()
        return image,device,runner

    def test_dispatch_scales_one_drag_and_does_not_click_actors(self):
        image,device,runner=self.runner();runner.observe_warning(image)
        self.assertEqual(device.taps,[]);self.assertEqual(len(device.swipes),1)
        self.assertEqual(device.swipes[0][-1],300)
        self.assertAlmostEqual(device.swipes[0][0],joystick_center(image)[0]*900/780)
        self.assertEqual(runner.warning_drags,1)
        self.assertEqual(runner.last_input_kind,'joystick')
        self.assertGreater(runner.panel_policy.reopen_after,time.monotonic()+2.5)

    def test_missing_control_does_not_consume_attempt_budget(self):
        image,device,runner=self.runner()
        with patch('legion.engine.escape_gesture',return_value=None):runner.observe_warning(image)
        self.assertEqual(runner.dodging.attempts,0)
        self.assertFalse(device.swipes or device.taps)

    def test_clear_frames_reset_drag_budget_for_next_warning(self):
        image,device,runner=self.runner()
        runner.dodging.attempts=8
        clear=plan();clear.state='clear';clear.destination=None
        runner.avoidance.update=lambda *args:clear
        for _ in range(3):runner.observe_warning(image)
        self.assertEqual(runner.dodging.attempts,0)
        runner.avoidance.update=lambda *args:plan()
        runner.observe_warning(image)
        self.assertEqual(len(device.swipes),1)

    def test_pause_during_drag_discards_old_plan_after_resume(self):
        image,device,runner=self.runner()
        def swipe(*args):device.swipes.append(args);runner.control.paused.set()
        device.swipe=swipe
        def resume():runner.control.paused.clear()
        runner.control.check=resume
        runner.observe_warning(image)
        self.assertEqual(len(device.swipes),1)
        self.assertIsNone(runner.movement.pending)

    def test_stale_plan_preview_and_stop_cannot_dispatch(self):
        for mode in ('stale','preview','stop'):
            image,device,runner=self.runner()
            if mode=='stale':runner.capture_started-=2
            if mode=='preview':runner.avoidance_mode='Preview'
            if mode=='stop':runner.control.stop.set()
            try:runner.observe_warning(image)
            except Stopped:pass
            self.assertFalse(device.swipes or device.taps,mode)

    def test_stop_during_bounded_drag_prevents_further_input(self):
        image,device,runner=self.runner()
        def swipe(*args):device.swipes.append(args);runner.control.stop.set()
        device.swipe=swipe
        with self.assertRaises(Stopped):runner.observe_warning(image)
        self.assertEqual(len(device.swipes),1)
        self.assertFalse(device.taps)
