import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch
import time
import numpy as np
from PIL import Image

from legion.held_joystick import HeldJoystick
from legion.avoidance import DodgePlan
from legion.engine import Runner
from test_runner import config,Device,FastControl


class HeldJoystickTests(unittest.TestCase):
    def parked_plan(self):
        ground=np.full((1387,780),255,np.uint8);danger=np.zeros_like(ground)
        danger[400:480,330:450]=255
        return DodgePlan('holding',danger,(390,735),party=((380,710),),
            mapped_ground=ground,screen_to_map=np.float64([[1,0,0],[0,1,0]]),
            purpose='wait',leader_verified=True,current_formation_clear=True)

    def parking_runner(self):
        runner=Runner(Device([]),config(),FastControl())
        runner.avoidance_mode='Dodge';runner.held_joystick=self.hold
        from legion.positions import PositionController
        runner.positioning=PositionController(None,None)
        runner.positioning.phase='escape';runner.positioning.phase_at=9.8
        runner.positioning.last_escape_input=9.8;runner.positioning.warning_at=9.8
        runner.native_size=(780,1387);runner.capture_started=9.9
        return runner

    def test_retreat_wait_centres_same_contact_and_still_requires_fresh_pixels(self):
        runner=self.parking_runner();plan=self.parked_plan()
        image=Image.new('RGB',(780,1387))
        self.hold.steer((390,965),(450,965),9.9,'escape')
        with patch('legion.engine.time.monotonic',return_value=10.),patch('legion.joystick.joystick_center',return_value=(390,965)):
            self.assertTrue(runner.hold_retreat_position(image,plan))
            self.assertEqual([c.args[0] for c in self.capture.joystick_touch.call_args_list],[0,2,2])
            self.assertEqual(self.capture.joystick_touch.call_args.args,(2,390.,965.))
            runner.capture_started=9.
            self.assertFalse(runner.hold_retreat_position(image,plan))
            runner.capture_started=9.9;runner.positioning.phase_at=0;runner.positioning.warning_at=5
            self.assertFalse(runner.hold_retreat_position(image,plan))
            runner.capture_started=9.9;runner.positioning.phase='fight'
            self.assertFalse(runner.hold_retreat_position(image,plan))
        self.control.stop.set();self.hold.tick();self.assertFalse(self.hold.active)

    def test_blocked_unverified_or_exposed_party_cannot_authorize_center(self):
        runner=self.parking_runner();image=Image.new('RGB',(780,1387))
        for problem in ('blocked','candidate','checking','unverified','exposed','offscreen','old-warning','missing-map','no-success'):
            with self.subTest(problem=problem):
                plan=self.parked_plan();runner.positioning.warning_at=9.8
                runner.positioning.last_escape_input=9.8
                if problem in ('blocked','candidate','checking'):plan.state=problem
                elif problem=='unverified':plan.leader_verified=False
                elif problem=='exposed':plan.party=((390,440),)
                elif problem=='offscreen':plan.party=((800,700),)
                elif problem=='old-warning':runner.positioning.warning_at=7.4
                elif problem=='missing-map':plan.mapped_ground=None
                elif problem=='no-success':runner.positioning.last_escape_input=None
                with patch('legion.engine.time.monotonic',return_value=10.),patch('legion.joystick.joystick_center',return_value=(390,965)):
                    self.assertFalse(runner.hold_retreat_position(image,plan))
        self.capture.joystick_touch.assert_not_called()

    def test_runner_releases_instead_of_centering_when_escape_plan_is_blocked(self):
        runner=self.parking_runner();image=Image.new('RGB',(780,1387))
        plan=self.parked_plan();plan.state='blocked';plan.current_formation_clear=False
        runner.avoidance.update=Mock(return_value=plan)
        runner.avoidance.leader_verified=True
        runner.combat_checked_image=image;runner.record_warning=Mock();runner.show_plan=Mock()
        self.hold.steer((390,965),(450,965),9.9,'escape')
        with patch('legion.engine.time.monotonic',return_value=10.):
            runner.observe_warning(image)
        self.assertFalse(self.hold.active)
        self.assertEqual([call.args[0] for call in self.capture.joystick_touch.call_args_list],[0,2,1])

    def test_gather_dispatch_clips_to_original_deadline_for_both_inputs(self):
        for held in (True,False):
            with self.subTest(held=held):
                runner=Runner(Device([]),config(),FastControl())
                runner.cfg['avoidance_input']='Joystick drag'
                runner.avoidance_mode='Dodge';runner.native_size=(780,1387);runner.capture_started=9.9
                runner.held_joystick=self.hold if held else None
                image=Image.new('RGB',(780,1387))
                plan=self.parked_plan();plan.state='candidate';plan.purpose='gather'
                plan.destination=(500,500);plan.gather_until=10.2
                runner.avoidance.update=Mock(return_value=plan);runner.combat_checked_image=image
                runner.record_warning=Mock();runner.show_plan=Mock();runner.adb.swipe=Mock()
                runner.refresh_escape_plan=Mock(side_effect=lambda image,plan:(image,plan))
                runner.dodging.points=Mock(return_value=[plan.destination])
                with patch('legion.engine.time.monotonic',return_value=10.),patch('legion.engine.escape_gesture',return_value=(390,965,450,965,650)):
                    runner.observe_warning(image)
                self.assertEqual(runner.warning_drags,1)
                if held:
                    self.assertLessEqual(self.hold.deadline,10.2)
                    self.assertGreater(self.hold.deadline,10.15)
                    self.hold.release()
                else:
                    self.assertLessEqual(runner.adb.swipe.call_args.args[-1],200)
                    self.assertGreater(runner.adb.swipe.call_args.args[-1],150)

    def test_expired_or_missing_gather_deadline_cannot_dispatch(self):
        for deadline in (None,9.99,float('nan'),float('inf')):
            with self.subTest(deadline=deadline):
                runner=Runner(Device([]),config(),FastControl())
                runner.cfg['avoidance_input']='Joystick drag'
                runner.avoidance_mode='Dodge';runner.native_size=(780,1387);runner.capture_started=9.9
                runner.held_joystick=self.hold
                image=Image.new('RGB',(780,1387))
                plan=self.parked_plan();plan.state='candidate';plan.purpose='gather'
                plan.destination=(500,500);plan.gather_until=deadline
                runner.avoidance.update=Mock(return_value=plan);runner.combat_checked_image=image
                runner.record_warning=Mock();runner.show_plan=Mock()
                runner.refresh_escape_plan=Mock(side_effect=lambda image,plan:(image,plan))
                runner.dodging.points=Mock(return_value=[plan.destination])
                with patch('legion.engine.time.monotonic',return_value=10.),patch('legion.engine.escape_gesture',return_value=(390,965,450,965,650)):
                    runner.observe_warning(image)
                self.assertEqual(runner.warning_drags,0)
                self.assertIsNone(runner.first_warning_input_at)
        self.capture.joystick_touch.assert_not_called()

    def setUp(self):
        self.now=10.
        self.capture=SimpleNamespace(stopped=threading.Event(),joystick_touch=Mock())
        self.control=SimpleNamespace(stop=threading.Event(),paused=threading.Event())
        self.hold=HeldJoystick(self.capture,self.control,clock=lambda:self.now,start_worker=False)

    def tearDown(self):self.hold.close()

    def steer(self,purpose='fight'):
        return self.hold.steer((450,1115),(390,1075),self.now-.1,purpose)

    def test_renewals_keep_one_contact_and_account_actual_time(self):
        self.assertTrue(self.steer())
        for _ in range(8):
            self.now+=.2;self.assertTrue(self.steer())
        self.assertEqual([c.args[0] for c in self.capture.joystick_touch.call_args_list],[0]+[2]*9)
        self.assertEqual(self.hold.origin,(450,1115))
        self.assertAlmostEqual(self.hold.take_seconds(),1.6)
        self.assertAlmostEqual(self.hold.take_seconds(),0)
        self.hold.release()
        self.assertIsNone(self.hold.origin)
        self.assertEqual(self.capture.joystick_touch.call_args.args[0],1)

    def test_warning_redirects_contact_without_waiting_or_fighting_budget(self):
        self.steer();self.now+=.2;self.steer('escape');self.now+=.3
        self.assertAlmostEqual(self.hold.take_seconds(),.2)
        self.assertAlmostEqual(self.hold.take_seconds('escape'),.3)
        self.assertEqual([c.args[0] for c in self.capture.joystick_touch.call_args_list],[0,2,2])

    def test_pause_stop_and_connection_shutdown_release(self):
        for event in (self.control.paused,self.control.stop,self.capture.stopped):
            self.steer();event.set();self.hold.tick()
            self.assertFalse(self.hold.active)
            self.assertEqual(self.capture.joystick_touch.call_args.args[0],1)
            event.clear()

    def test_expired_origin_cannot_silently_start_a_new_contact(self):
        self.steer();origin=self.hold.origin;self.now+=.7
        self.assertFalse(self.hold.steer((450,1115),(390,1075),self.now-.1,expected_origin=origin))
        self.assertEqual([c.args[0] for c in self.capture.joystick_touch.call_args_list],[0,2,1])
        self.assertIsNone(self.hold.origin)

    def test_stalled_planning_releases_without_another_frame(self):
        self.steer();self.now+=.66;self.hold.tick()
        self.assertFalse(self.hold.active)
        self.assertFalse(self.hold.steer((450,1115),(390,1075),self.now-1))

    def test_uncertain_move_delivery_releases(self):
        def send(action,*point):
            if action==2:raise OSError('connection lost')
        self.capture.joystick_touch.side_effect=send
        with self.assertRaises(OSError):self.steer()
        self.assertFalse(self.hold.active)
        self.assertEqual(self.capture.joystick_touch.call_args.args[0],1)

    def test_uncertain_down_delivery_also_releases(self):
        def send(action,*point):
            if action==0:raise OSError('partial write')
        self.capture.joystick_touch.side_effect=send
        with self.assertRaises(OSError):self.steer()
        self.assertFalse(self.hold.active)
        self.assertEqual(self.capture.joystick_touch.call_args.args[0],1)

    def test_timed_stop_releases_contact(self):
        self.steer();self.control.session=SimpleNamespace(immediate_due=True)
        self.hold.tick();self.assertFalse(self.hold.active)
        self.assertFalse(self.steer())

    def test_close_releases_and_prevents_new_contact(self):
        self.steer();self.hold.close()
        self.assertFalse(self.steer())
        self.assertFalse(self.hold.active)

    def test_runner_holds_redirects_to_escape_then_releases_without_adb_swipes(self):
        cfg=config();cfg.update(avoidance_mode='Dodge',avoidance_input='Joystick drag')
        device=Device([]);runner=Runner(device,cfg,FastControl())
        image=Image.new('RGB',(780,1387));runner.native_size=image.size
        ground=np.full((1387,780),255,np.uint8);danger=np.zeros_like(ground)
        plan=DodgePlan('candidate',danger,(390,700),(500,500),mapped_ground=ground,purpose='fight')
        capture=SimpleNamespace(stopped=threading.Event(),joystick_touch=Mock())
        runner.held_joystick=HeldJoystick(capture,runner.control,start_worker=False)
        runner.avoidance.update=Mock(return_value=plan)
        runner.combat_checked_image=image
        runner.record_warning=Mock();runner.show_plan=Mock()
        try:
            with patch('legion.engine.escape_gesture',return_value=(390,967,440,917,300)):
                for purpose in ('fight','fight','escape'):
                    plan.purpose=purpose;runner.capture_started=time.monotonic()
                    runner.observe_warning(image)
                plan.state='clear';plan.destination=None
                runner.capture_started=time.monotonic();runner.observe_warning(image)
            self.assertEqual([c.args[0] for c in capture.joystick_touch.call_args_list],[0,2,2,2,1])
            self.assertEqual(device.swipes,[])
            self.assertEqual(device.taps,[])
        finally:runner.held_joystick.close()

    def test_rejected_stale_plan_is_not_logged_or_counted_as_delivered(self):
        cfg=config();cfg.update(avoidance_mode='Dodge',avoidance_input='Joystick drag')
        logs=[];runner=Runner(Device([]),cfg,FastControl(),lambda k,v:logs.append(v) if k=='log' else None)
        image=Image.new('RGB',(780,1387));runner.native_size=image.size
        ground=np.full((1387,780),255,np.uint8)
        plan=DodgePlan('candidate',np.zeros_like(ground),(390,700),(500,500),mapped_ground=ground)
        capture=SimpleNamespace(stopped=threading.Event(),joystick_touch=Mock())
        runner.held_joystick=HeldJoystick(capture,runner.control,start_worker=False)
        runner.avoidance.update=Mock(return_value=plan);runner.combat_checked_image=image
        runner.record_warning=Mock();runner.show_plan=Mock()
        try:
            with patch('legion.engine.escape_gesture',return_value=(390,967,440,917,300)):
                runner.capture_started=time.monotonic()-.5
                runner.observe_warning(image)
                capture.joystick_touch.assert_not_called()
                self.assertIsNone(runner.first_warning_input_at)
                self.assertEqual(runner.warning_drags,0)
                self.assertEqual(runner.dodging.attempts,0)
                self.assertTrue(any('input not sent' in s for s in logs))
                self.assertFalse(any('Movement sent' in s for s in logs))
                # A genuinely new frame can retry immediately, without the
                # rejected attempt consuming its cooldown or eight-try budget.
                runner.capture_started=time.monotonic()-.1
                runner.observe_warning(image)
                self.assertEqual(runner.warning_drags,1)
                self.assertTrue(any('Movement sent' in s for s in logs))
        finally:runner.held_joystick.close()

    def test_rejected_continuation_does_not_refund_an_earlier_start(self):
        cfg=config();cfg.update(avoidance_mode='Dodge',avoidance_input='Joystick drag')
        runner=Runner(Device([]),cfg,FastControl())
        image=Image.new('RGB',(780,1387));runner.native_size=image.size
        ground=np.full((1387,780),255,np.uint8)
        plan=DodgePlan('candidate',np.zeros_like(ground),(390,700),(500,500),mapped_ground=ground)
        runner.held_joystick=self.hold
        self.assertTrue(self.hold.steer((390,965),(440,917),9.9,'escape'))
        runner.dodging.purpose='escape';runner.dodging.attempts=8;runner.dodging.last_move=9.9
        runner.avoidance.update=Mock(return_value=plan);runner.combat_checked_image=image
        runner.record_warning=Mock();runner.show_plan=Mock()
        with patch('legion.engine.time.monotonic',return_value=10.),\
                patch('legion.engine.escape_gesture',return_value=(390,965,440,917,300)):
            runner.capture_started=9.5  # Accepted by planner; rejected by direct input's400ms limit.
            runner.observe_warning(image)
        self.assertEqual(runner.dodging.attempts,8)
        self.assertEqual(runner.dodging.last_move,9.9)
        self.assertEqual(runner.warning_drags,0)
        self.assertIsNone(runner.first_warning_input_at)
        self.assertEqual([call.args[0] for call in self.capture.joystick_touch.call_args_list],[0,2])


if __name__=='__main__':unittest.main()
