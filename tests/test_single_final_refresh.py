"""Plan on a confirmed scan; register current pixels once before held input."""
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch, call

import numpy as np
from PIL import Image

from legion.avoidance import DodgePlan
from legion.engine import Runner, RunError, SetupError
from legion.held_joystick import HeldJoystick
from legion.navigation import MapView
from legion.warning_scan import ScanFrame
from test_runner import Device, FastControl, config


class SingleFinalRefreshTests(unittest.TestCase):
    def setUp(self):
        cfg=config();cfg.update(avoidance_mode='Dodge',avoidance_input='Joystick drag')
        self.r=Runner(Device([]),cfg,FastControl())
        self.clock=10.30
        self.image=Image.new('RGB',(780,1387),(90,90,90));self.fresh=self.image.copy()
        ground=np.full((1387,780),255,np.uint8)
        danger=np.zeros_like(ground);danger[680:790,340:450]=255
        self.view=MapView(np.float64([[1,0,0],[0,1,0]]),ground,80,0,np.asarray(self.image))
        self.plan=DodgePlan('candidate',danger,(390,735),(500,500),
                            mapped_ground=ground,screen_to_map=self.view.screen_to_map)
        self.capture=SimpleNamespace(stopped=threading.Event(),joystick_touch=Mock(),
                                     latest=Mock(return_value=(self.fresh,10.22)))
        self.hold=HeldJoystick(self.capture,self.r.control,clock=lambda:self.clock,start_worker=False)
        self.addCleanup(self.hold.close)
        r=self.r;r.held_joystick=self.hold;r.live_capture=self.capture;r.map_tracker=object()
        r.capture_started=10.;r.native_size=self.image.size;r.last_image=self.image
        r.fast_map_view=self.view;r.fast_warning_mask=danger;r.fast_raw_warning=np.zeros_like(danger)
        r.warning_observed_at=9.95;r.last_scan_frame=r.last_video_frame=10.
        r.warning_scanner=SimpleNamespace(sample=Mock(return_value=None),evidence=Mock(return_value=(None,None)),
            events=Mock(return_value=[]),last_confirmation=Mock(return_value=9.95),stats=Mock(return_value='test'))
        r.avoidance.current_view=self.view;r.avoidance.leader_verified=False
        r.avoidance.leader=Mock();r.avoidance.leader.locate.return_value=(390,735)
        self.plans=[self.plan];self.observations=[];self.registration_sources=[]
        self.observation_cost=.10;self.registration_cost=.06
        r.avoidance.update=Mock(side_effect=self.observe)
        r.ensure_combat_screen=Mock();r.record_warning=Mock();r.show_plan=Mock()
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        self.stack.enter_context(patch('legion.engine.time.monotonic',side_effect=lambda:self.clock))
        self.stack.enter_context(patch('legion.engine.normalized',side_effect=lambda image:image))
        self.death=self.stack.enter_context(patch('legion.defeat.defeat_screen',return_value=None))
        self.stack.enter_context(patch('legion.steering.party_positions',return_value=[]))
        self.seed=self.stack.enter_context(patch('legion.steering.SceneryReference',side_effect=self.reference))
        self.gesture=self.stack.enter_context(patch('legion.engine.escape_gesture',return_value=(390,967,440,917,300)))

    def observe(self,image,now,mask,view,evidence,captured,raw,managed):
        self.observations.append((image,captured,managed))
        self.clock+=self.observation_cost
        self.r.avoidance.current_view=view
        self.r.avoidance.diagnostic={'warning_observed_at':9.95}
        return self.plans.pop(0) if len(self.plans)>1 else self.plans[0]

    def reference(self,image,view,captured,panel,**kwargs):
        self.registration_sources.append((image,captured,len(self.observations)))
        def align(fresh,at,panel):
            self.clock+=self.registration_cost
            return self.view
        return SimpleNamespace(usable=lambda *args:True,align=align,failure=None)

    def run_observation(self):return self.r.observe_warning(self.image)

    def assert_no_input(self):
        self.capture.joystick_touch.assert_not_called()
        self.assertIsNone(self.r.first_warning_input_at)

    def test_candidate_plans_original_once_then_dispatches_from_fresh_source(self):
        self.run_observation()
        self.assertEqual(self.observations,[(self.image,10.,True)])
        self.assertEqual(self.registration_sources,[(self.image,10.,1)])
        self.assertEqual(self.capture.latest.call_args_list,
            [call(after=10.,max_age=.25),call(after=10.22,max_age=.25)])
        self.assertEqual(self.r.capture_started,10.22)
        self.assertEqual(self.r.warning_observed_at,9.95)
        self.assertEqual(self.capture.joystick_touch.call_count,2)
        self.assertIs(self.gesture.call_args.args[0],self.fresh)
        self.r.avoidance.leader.locate.assert_called_once_with(self.fresh,self.view,10.22)
        self.assertTrue(self.r.avoidance.diagnostic['single_final_refresh'])
        self.assertEqual(self.r.avoidance.diagnostic['steering_refreshed_from'],10.)

    def test_newer_completed_scan_is_still_used_without_raw_preplanning(self):
        ready=ScanFrame(self.fresh,10.20,self.fresh,self.plan.danger,self.view,9.95)
        self.r.warning_scanner.sample.return_value=ready
        self.run_observation()
        self.assertEqual(self.observations,[(self.fresh,10.20,True)])
        self.capture.latest.assert_not_called();self.seed.assert_not_called()
        self.assertTrue(self.r.avoidance.diagnostic['warning_refresh_from_scanner'])
        self.assertEqual(self.r.warning_observed_at,9.95)
        self.assertEqual(self.capture.joystick_touch.call_count,2)

    def check_non_candidate_retry(self,state):
        self.plans=[replace(self.plan,state=state,destination=None),self.plan]
        position=SimpleNamespace(fight_input_seconds=0,phase='escape',warning_at=9.95,
            profile=None,route_note=None,input_episode_at=9.95,update=Mock(side_effect=lambda image,plan,*args,**kwargs:plan),
            check_movement=Mock(side_effect=lambda plan,*args:plan),input_sent=Mock())
        self.r.positioning=position;self.r.positioning_engaged=True
        self.run_observation()
        self.assertEqual([(at,managed) for _,at,managed in self.observations],[(10.,True),(10.22,True)])
        position.update.assert_called_once()
        self.assertIs(position.update.call_args.args[0],self.fresh)
        self.assertEqual(self.r.warning_observed_at,9.95)
        self.assertGreaterEqual(self.r.record_warning.call_args.args[2],.25)
        self.assertFalse(self.r.avoidance.diagnostic['single_final_refresh'])
        self.assertTrue(self.r.avoidance.diagnostic['warning_preplanning_retry'])

    def test_blocked_plan_retries_only_a_genuinely_newer_frame_before_positioning(self):
        self.check_non_candidate_retry('blocked')

    def test_clear_plan_retries_newer_pixels_for_now_near_warning(self):
        self.check_non_candidate_retry('clear')

    def test_checking_plan_retries_newer_registered_pixels(self):
        self.check_non_candidate_retry('checking')

    def test_blocked_without_new_pixels_does_not_reobserve_or_move(self):
        self.plans=[replace(self.plan,state='blocked',destination=None)]
        self.capture.latest.return_value=None
        self.run_observation()
        self.assertEqual(len(self.observations),1);self.assert_no_input()

    def test_nonmanaged_path_keeps_preplanning_registration(self):
        self.r.map_tracker=None
        self.run_observation()
        self.assertEqual(self.registration_sources,[(self.image,10.,0)])
        self.assertEqual(self.observations,[(self.fresh,10.22,False)])
        self.assertFalse(self.r.avoidance.diagnostic['single_final_refresh'])

    def test_no_new_capture_after_slow_planning_fails_held_deadline(self):
        self.observation_cost=.15;self.capture.latest.return_value=None
        self.run_observation();self.assert_no_input()
        self.assertEqual(self.r.dodging.attempts,0)
        self.assertEqual(self.r.capture_started,10.)

    def test_late_registration_does_not_renew_source_deadline(self):
        self.registration_cost=.30
        self.run_observation();self.assert_no_input()
        self.assertEqual(self.r.capture_started,10.22)
        self.assertEqual(self.r.dodging.attempts,0)

    def test_expired_old_plan_cannot_cross_long_source_gap(self):
        self.clock=10.8;self.capture.latest.return_value=(self.fresh,10.62)
        self.run_observation();self.assert_no_input();self.seed.assert_not_called()
        self.assertEqual(self.r.capture_started,10.)
        self.assertEqual(self.r.avoidance.diagnostic['steering_refresh_blocked'],'not a recent registered escape')

    def test_new_confirmed_hazard_at_target_blocks_dispatch(self):
        danger=np.zeros_like(self.plan.danger);danger[499:502,499:502]=255
        self.r.warning_scanner.evidence.return_value=(danger,10.20)
        self.run_observation();self.assert_no_input()
        self.assertEqual(self.r.avoidance.diagnostic['steering_refresh_blocked'],'destination covered or in danger')

    def test_current_death_menu_layout_and_resolution_guards(self):
        self.death.return_value='death'
        # Old-frame preparation is now before the final capture selection.
        # The actual selected death/menu pixels must still prevent all input.
        self.run_observation();self.assert_no_input();self.seed.assert_called_once()
        self.death.return_value=None
        self.r.ensure_combat_screen.side_effect=lambda image: (_ for _ in ()).throw(RunError('menu')) if image is self.fresh else None
        with self.assertRaises(RunError):self.run_observation()
        self.assert_no_input()
        self.r.ensure_combat_screen.side_effect=lambda image:setattr(self.r.panel_policy,'hidden',True) if image is self.fresh else None
        self.run_observation();self.assert_no_input()
        self.r.ensure_combat_screen.side_effect=None
        self.capture.latest.return_value=(Image.new('RGB',(900,1600)),10.22)
        with self.assertRaises(SetupError):self.run_observation()
        self.assert_no_input()

    def test_missing_current_control_still_blocks_input(self):
        self.gesture.return_value=None
        self.run_observation();self.assert_no_input()

    def test_current_registered_route_failure_still_blocks_input(self):
        self.view.walkable[490:511,490:511]=0
        self.run_observation();self.assert_no_input()
        self.assertEqual(self.r.avoidance.diagnostic['steering_refresh_blocked'],'destination not walkable')


if __name__=='__main__':unittest.main()
