import unittest
from unittest.mock import Mock, patch
from dataclasses import replace
import cv2
import numpy as np
from PIL import Image
from legion.avoidance import DodgePlan
from legion.navigation import MapView
from legion.steering import refresh_escape, refresh_travel_view, refresh_warning_view, RetreatScenery, TravelScenery


class SteeringTests(unittest.TestCase):
    def test_confirmed_warning_moves_with_camera_before_planning(self):
        image,view,plan=self.scene()
        fresh=Image.fromarray(cv2.warpAffine(np.asarray(image),np.float64([[1,0,10],[0,1,4]]),image.size))
        current,mask=refresh_warning_view(image,view,plan.danger,10,fresh,10.2,None)
        self.assertTrue(np.allclose(current.screen_to_map@np.array([400,739,1]),[390,735],atol=1))
        self.assertTrue(mask[739,400]);self.assertFalse(mask[681,341])
        self.assertGreaterEqual(np.count_nonzero(mask),np.count_nonzero(plan.danger)*.99)
        for new,at,warning in ((fresh,10.6,plan.danger),(fresh,10,plan.danger),
                (Image.new('RGB',image.size),10.2,plan.danger),(fresh,10.2,np.zeros_like(plan.danger))):
            self.assertIsNone(refresh_warning_view(image,view,warning,10,new,at,None))

    def test_registered_travel_updates_pixels_without_renewing_absolute_match_age(self):
        from legion.navigation import MapNavigator
        image,view,_=self.scene();nav=object.__new__(MapNavigator)
        nav.tracking=(None,None,None);nav.tracking_at=10.;nav.coordinate_reference=None
        nav.follow_registered(image,view)
        self.assertEqual(nav.tracking_at,10.)
        self.assertIsNone(nav.coordinate_reference)
        self.assertTrue(np.allclose(nav.tracking[1],view.scenery_points))
        self.assertTrue(np.allclose(nav.tracking[2],view.scenery_points))

    def test_travel_tracks_fresh_scenery_but_renews_absolute_reference(self):
        image,view,_=self.scene();nav=Mock();nav.locate.return_value=view
        track=TravelScenery();self.assertIs(track.locate(image,nav,10,None),view)
        for n in range(1,5):
            fresh=Image.fromarray(cv2.warpAffine(np.asarray(image),np.float64([[1,0,n*5],[0,1,n*2]]),image.size))
            current=track.locate(fresh,nav,10+n*.3,None)
            self.assertTrue(np.allclose(current.screen_to_map@np.array([390+n*5,735+n*2,1]),[390,735],atol=2))
        nav.locate.assert_called_once()
        track.refreshed(fresh,current,11.25);self.assertEqual(track.origin,10)
        nav.locate.return_value=None
        self.assertIsNone(track.locate(Image.new('RGB',image.size),nav,11.4,None))
        self.assertIsNone(track.locate(fresh,nav,12.01,None))
        self.assertEqual(nav.locate.call_count,3)

    def test_slow_travel_reference_registers_new_pixels_without_reusing_old_pose(self):
        image,view,_=self.scene()
        fresh=Image.fromarray(cv2.warpAffine(np.asarray(image),np.float64([[1,0,20],[0,1,8]]),image.size))
        current=refresh_travel_view(image,view,10,fresh,11,None)
        self.assertIsNotNone(current)
        self.assertTrue(np.allclose(current.screen_to_map@np.array([410,743,1]),[390,735],atol=2))
        self.assertIsNone(refresh_travel_view(image,view,10,fresh,11.51,None))
        self.assertIsNone(refresh_travel_view(image,view,10,Image.new('RGB',image.size),11,None))
        self.assertIsNone(refresh_travel_view(image,view,10,fresh,10,None))

    def test_retreat_camera_gap_tracks_fresh_pixels_without_renewing_absolute_age(self):
        image,view,plan=self.scene();track=RetreatScenery()
        self.assertIs(track.observe(image,view,10,None,False),view)
        for n in range(1,6):
            fresh=Image.fromarray(cv2.warpAffine(np.asarray(image),np.float64([[1,0,n*5],[0,1,n*2]]),image.size))
            recovered=track.observe(fresh,None,10+n*.35,None,True)
            self.assertIsNotNone(recovered)
            self.assertTrue(np.allclose(recovered.screen_to_map@np.array([390+n*5,735+n*2,1]),[390,735],atol=2))
        self.assertIsNone(track.observe(fresh,None,12.01,None,True))
        self.assertEqual(track.origin,10)

    def test_retreat_camera_recovery_rejects_unknown_pixels_gaps_and_idle(self):
        image,view,plan=self.scene()
        for fresh,at,retreating in ((image,10.6,True),(image,10.1,False),
                                   (Image.new('RGB',image.size),10.1,True),
                                   (Image.new('RGB',(400,600)),10.1,True)):
            track=RetreatScenery();track.observe(image,view,10,None,True)
            self.assertIsNone(track.observe(fresh,None,at,None,retreating))

    def scene(self):
        rng=np.random.default_rng(14)
        background=rng.integers(90,190,(1387,780,3),dtype=np.uint8)
        background=cv2.GaussianBlur(background,(5,5),0)
        image=Image.fromarray(background)
        ground=np.full((1387,780),255,np.uint8)
        points=np.float32([(x,y) for y in range(250,1000,80) for x in range(150,600,65)])
        view=MapView(np.float64([[1,0,0],[0,1,0]]),ground,80,0,background,scenery_points=points)
        danger=np.zeros_like(ground);danger[680:790,340:450]=255
        plan=DodgePlan('candidate',danger,(390,735),(500,500),mapped_ground=ground,screen_to_map=view.screen_to_map,leader_verified=True)
        return image,view,plan

    def test_refresh_tracks_camera_without_changing_world_destination(self):
        image,view,plan=self.scene()
        fresh=Image.fromarray(cv2.warpAffine(np.asarray(image),np.float64([[1,0,10],[0,1,4]]),image.size))
        leader=Mock();leader.locate.return_value=(400,739)
        result,current=refresh_escape(image,plan,view,10,fresh,10.15,None,leader,(.5,.53))
        self.assertTrue(np.allclose(result.destination,(510,504),atol=1))
        self.assertEqual(result.anchor,(400,739));self.assertTrue(result.leader_verified)
        self.assertTrue(result.danger[739,400]);self.assertFalse(result.danger[500,565])
        self.assertTrue(np.allclose(current.screen_to_map@[*result.destination,1],plan.destination,atol=1))
        self.assertTrue(np.array_equal(view.screen_to_map,np.float64([[1,0,0],[0,1,0]])))

    def test_blank_teleport_old_frame_and_non_escape_never_refresh(self):
        image,view,plan=self.scene();leader=Mock();leader.locate.return_value=(390,735)
        for fresh,at,attempt in ((Image.new('RGB',image.size),10.15,plan),
                                  (image,10.51,plan),(image,10,plan),
                                  (image,10.1,replace(plan,purpose='fight')),
                                  (image,10.1,replace(plan,screen_to_map=None))):
            self.assertIsNone(refresh_escape(image,attempt,view,10,fresh,at,None,leader,(.5,.53)))

    def test_missing_verified_leader_and_covered_destination_block_refresh(self):
        image,view,plan=self.scene();leader=Mock();leader.locate.return_value=None
        self.assertIsNone(refresh_escape(image,plan,view,10,image,10.1,None,leader,(.5,.53)))
        leader.locate.return_value=(390,735)
        for point in ((690,970),(390,735)):
            self.assertIsNone(refresh_escape(image,replace(plan,destination=point),view,10,image,10.1,None,leader,(.5,.53)))
        view.walkable[490:511,490:511]=0
        self.assertIsNone(refresh_escape(image,plan,view,10,image,10.1,None,leader,(.5,.53)))


    def test_newly_confirmed_expansion_blocks_old_destination(self):
        image,view,plan=self.scene();leader=Mock();leader.locate.return_value=(390,735)
        expanded=np.zeros_like(plan.danger);expanded[495:505,495:505]=255
        evidence=Mock(return_value=(expanded,10.05))
        self.assertIsNone(refresh_escape(image,plan,view,10,image,10.1,None,leader,(.5,.53),evidence=evidence))
        evidence.assert_called_once()

    def test_longer_planning_gap_still_requires_registered_fresh_scenery(self):
        image,view,plan=self.scene();leader=Mock();leader.locate.return_value=(390,735)
        self.assertIsNotNone(refresh_escape(image,plan,view,10,image,10.45,None,leader,(.5,.53)))
        unrelated=Image.fromarray(np.random.default_rng(9).integers(0,256,(1387,780,3),dtype=np.uint8))
        self.assertIsNone(refresh_escape(image,plan,view,10,unrelated,10.45,None,leader,(.5,.53)))


class FormationRefreshTests(unittest.TestCase):
    def setUp(self):
        self.image,self.view,plan=SteeringTests().scene()
        self.plan=replace(plan,anchor=(500,550),destination=(500,450),
                          whole_party_clear=True,automatic_target=True)
        self.leader=Mock();self.leader.locate.return_value=self.plan.anchor

    @staticmethod
    def follower(image,feet):
        from PIL import ImageDraw
        x,y=feet;draw=ImageDraw.Draw(image)
        draw.rectangle((x-42,y-173,x+42,y-162),fill=(0,0,0))
        draw.rectangle((x-40,y-170,x+40,y-165),fill=(40,230,60))

    def refresh(self,plan=None,fresh=None,**kwargs):
        return refresh_escape(self.image,plan or self.plan,self.view,10,
                              fresh or self.image,10.2,None,self.leader,(.5,.53),**kwargs)

    def test_fresh_follower_blocks_previously_clear_automatic_target(self):
        result,_=self.refresh()
        self.assertTrue(result.whole_party_clear)
        fresh=self.image.copy();self.follower(fresh,(390,840))
        diagnostic={}
        self.assertIsNone(self.refresh(fresh=fresh,diagnostic=diagnostic))
        self.assertIn('formation',diagnostic['steering_refresh_blocked'])
        # The leader endpoint itself is clear and walkable: the newly observed
        # follower's projected endpoint is what invalidates this direction.
        self.assertFalse(self.plan.danger[450,500])
        self.assertTrue(self.view.walkable[439:462,489:512].all())

    def test_new_hazard_rechecks_partial_progress_at_original_boundary(self):
        plan=replace(self.plan,anchor=(390,735),destination=(500,500))
        self.leader.locate.return_value=plan.anchor
        self.assertTrue(self.refresh(plan)[0].whole_party_clear)
        for edge,accepted in ((629,False),(630,True)):
            with self.subTest(edge=edge):
                observed=np.zeros_like(plan.danger);observed[edge,500]=255
                evidence=Mock(return_value=(observed,10.1))
                result=self.refresh(plan,evidence=evidence)
                evidence.assert_called_once()
                if not accepted:
                    self.assertIsNone(result)
                    continue
                refreshed,_=result
                self.assertEqual(refreshed.destination,plan.destination)
                self.assertFalse(refreshed.whole_party_clear)
                self.assertIn('followers still need rechecking',refreshed.reason)
                clearance=cv2.distanceTransform((refreshed.danger==0).astype(np.uint8),cv2.DIST_L2,5)
                # Both endpoints remain outside the hazard, but 39px of
                # formation gain is insufficient and the original 40px passes.
                self.assertEqual(clearance[500,500],40)

    def test_configured_party_radius_updates_projected_clearance(self):
        ordinary,_=self.refresh(party_radius=140)
        larger,_=self.refresh(party_radius=240)
        self.assertTrue(ordinary.whole_party_clear)
        self.assertFalse(larger.whole_party_clear)
        self.assertEqual(larger.destination,ordinary.destination)

    def test_camera_translation_reads_fresh_party_and_preserves_world_target(self):
        from legion.avoidance import party_positions,world_mask
        self.follower(self.image,(450,600))
        party=party_positions(self.image,world_mask(self.image.size,None),self.plan.anchor)
        self.assertEqual(len(party),1)
        plan=replace(self.plan,party=party)
        fresh=Image.fromarray(cv2.warpAffine(np.asarray(self.image),
            np.float64([[1,0,10],[0,1,4]]),self.image.size))
        self.leader.locate.return_value=(510,554)
        result,current=self.refresh(plan,fresh)
        self.assertTrue(result.whole_party_clear)
        self.assertTrue(result.automatic_target)
        np.testing.assert_allclose(result.party,np.array(party)+(10,4),atol=1)
        np.testing.assert_allclose(current.screen_to_map@[*result.destination,1],plan.destination,atol=1)

    def test_route_waypoint_keeps_its_own_admission_rule(self):
        from legion.positions import PositionController
        controller=PositionController(None,Mock(),{'fight':[500,550],'escape':[500,450]})
        with patch('legion.positions.waypoint',return_value=((500,450),self.view.walkable)):
            waypoint=controller.update(self.image,self.plan,self.view,10,warning_seen=10)
        self.assertFalse(waypoint.automatic_target)
        fresh=self.image.copy();self.follower(fresh,(390,840))
        # Automatic formation rejects this point above. A route's intermediate
        # waypoint retains its separate policy, regardless of descriptive text.
        waypoint.reason='Projected party clearance; verifying after movement.'
        result,_=self.refresh(waypoint,fresh)
        self.assertEqual(result.destination,waypoint.destination)
        self.assertFalse(result.whole_party_clear)
        self.assertTrue(result.party)

    def test_gather_keeps_directional_edge_checks_and_reads_fresh_party(self):
        from legion.joystick import escape_gesture
        from legion.positions import PositionController
        self.view.walkable[:,570:]=0
        danger=np.zeros_like(self.plan.danger);danger[500:650,300:440]=255
        base=replace(self.plan,danger=danger,destination=(530,550))
        controller=PositionController(None,Mock(),gather_enabled=True)
        controller.phase='escape';controller.warning_at=10
        controller.last_escape_input=10;controller.last_escape_direction=np.array([1.,0.])
        gathering=controller.gather(base,self.view,danger,10.1)
        self.assertIsNotNone(gathering);self.assertFalse(gathering.automatic_target)
        fresh=self.image.copy();self.follower(fresh,(490,600))
        result,_=self.refresh(gathering,fresh)
        self.assertEqual(result.destination,result.anchor)
        self.assertFalse(result.whole_party_clear);self.assertTrue(result.party)
        self.assertIsNotNone(escape_gesture(fresh,result,held_origin=(390,960)))

    def test_real_automatic_planner_marks_target_provenance(self):
        from legion.avoidance import AvoidanceObserver
        observer=AvoidanceObserver(None,navigator=Mock(),joystick=True)
        observer.leader=self.leader
        plan=observer.update(self.image,10,self.plan.danger,self.view,captured=10,
                             raw_warning=np.zeros_like(self.plan.danger),map_managed=True)
        self.assertEqual(plan.state,'candidate')
        self.assertTrue(plan.automatic_target)


class RunnerSteeringTests(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace
        from legion.engine import Runner
        from test_runner import config,Device,FastControl
        self.runner=Runner(Device([]),config(),FastControl())
        self.runner.avoidance_mode='Dodge';self.runner.held_joystick=Mock()
        self.old,self.view,self.plan=SteeringTests().scene()
        self.fresh=self.old.copy();r=self.runner
        r.capture_started=10.;r.native_size=self.old.size
        r.live_capture=SimpleNamespace(latest=Mock(return_value=(self.fresh,10.25)))
        r.avoidance.current_view=self.view;r.avoidance.leader=Mock()
        r.avoidance.leader.locate.return_value=(390,735)
        r.ensure_combat_screen=Mock()

    def test_warning_refresh_preserves_confirmation_and_uses_new_pixels(self):
        from unittest.mock import patch
        r=self.runner;r.fast_map_view=self.view;r.fast_warning_mask=self.plan.danger
        r.warning_observed_at=9.9;r.last_video_frame=10.;r.last_scan_frame=10.
        with patch('legion.engine.time.monotonic',return_value=10.4),patch('legion.defeat.defeat_screen',return_value=None):
            result=r.refresh_warning_frame(self.old)
        self.assertIs(result,self.fresh);self.assertIs(r.last_image,self.fresh)
        self.assertEqual(r.capture_started,10.25);self.assertEqual(r.warning_observed_at,9.9)
        self.assertEqual(r.last_scan_frame,10.25);self.assertEqual(r.last_video_frame,10.25)
        self.assertTrue(r.fast_warning_mask.any());self.assertFalse(r.fast_raw_warning.any())
        r.ensure_combat_screen.assert_called_once_with(self.fresh)
        r.held_joystick.steer.assert_not_called()

    def test_unconfirmed_pixels_do_not_start_preplanning_refresh(self):
        from unittest.mock import patch
        r=self.runner;r.fast_map_view=self.view;r.fast_warning_mask=np.zeros_like(self.plan.danger)
        with patch('legion.engine.time.monotonic',return_value=10.4):
            self.assertIs(r.refresh_warning_frame(self.old),self.old)
        r.live_capture.latest.assert_not_called()
        self.assertEqual(r.capture_started,10.)

    def test_warning_refresh_rejects_death_changed_layout_and_missing_new_frame(self):
        from unittest.mock import patch
        from legion.engine import RunError,SetupError
        r=self.runner;r.fast_map_view=self.view;r.fast_warning_mask=self.plan.danger
        with patch('legion.engine.time.monotonic',return_value=10.4):
            with patch('legion.defeat.defeat_screen',return_value='death'):
                with self.assertRaises(RunError):r.refresh_warning_frame(self.old)
            r.held_joystick.release.assert_called_once();r.held_joystick.reset_mock()
            with patch('legion.defeat.defeat_screen',return_value=None):
                r.ensure_combat_screen.side_effect=RunError('menu')
                with self.assertRaises(RunError):r.refresh_warning_frame(self.old)
                r.held_joystick.release.assert_called_once();r.held_joystick.reset_mock()
                r.ensure_combat_screen.side_effect=lambda image:setattr(r.panel_policy,'hidden',True)
                self.assertIsNone(r.refresh_warning_frame(self.old))
                r.held_joystick.release.assert_called_once();r.held_joystick.reset_mock()
                self.assertEqual(r.capture_started,10.25)
            r.live_capture.latest.return_value=(Image.new('RGB',(900,1600)),10.25)
            r.capture_started=10.
            r.fast_map_view=self.view;r.fast_warning_mask=self.plan.danger
            with self.assertRaises(SetupError):r.refresh_warning_frame(self.old)
            r.live_capture.latest.return_value=None
            self.assertIs(r.refresh_warning_frame(self.old),self.old)
        self.assertEqual(r.capture_started,10.)
        r.held_joystick.steer.assert_not_called()

    def test_layout_transition_discards_plan_without_slow_stage_recovery(self):
        from unittest.mock import patch
        r=self.runner;r.fast_map_view=self.view;r.fast_warning_mask=self.plan.danger
        r.cfg['avoidance_input']='Joystick drag'
        r.warning_observed_at=9.9;r.last_video_frame=10.;r.last_scan_frame=10.
        r.ensure_combat_screen.side_effect=lambda image:setattr(r.panel_policy,'hidden',True)
        r.avoidance.update=Mock();r.record_warning=Mock()
        with patch('legion.engine.time.monotonic',return_value=10.4),patch('legion.defeat.defeat_screen',return_value=None):
            plan=r.observe_warning(self.old)
        self.assertEqual(plan.state,'checking')
        self.assertIn('layout changed',plan.reason)
        self.assertEqual(r.capture_started,10.25)
        self.assertIs(r.last_image,self.fresh)
        self.assertEqual(r.last_scan_frame,10.25)
        self.assertIsNone(r.fast_warning_mask);self.assertIsNone(r.fast_map_view)
        self.assertEqual(r.warning_observed_at,9.9)
        r.avoidance.update.assert_not_called()
        r.held_joystick.release.assert_called_once()
        r.held_joystick.steer.assert_not_called()
        self.assertEqual(r.record_warning.call_args.args[-1],0)
        self.assertFalse(r.control.waits)

        # A new registered observation can resume immediately. The discarded
        # layout-change plan never gets sent, and no stage-recovery sleep runs.
        r.fast_map_view=self.view;r.fast_warning_mask=self.plan.danger
        r.capture_started=10.32;r.combat_checked_image=self.fresh
        r.avoidance.update.return_value=self.plan
        with patch('legion.engine.time.monotonic',return_value=10.5), \
                patch('legion.engine.escape_gesture',return_value=(390,965,440,920,300)):
            resumed=r.observe_warning(self.fresh)
        self.assertEqual(resumed.state,'candidate')
        r.held_joystick.steer.assert_called_once()
        self.assertEqual(r.held_joystick.steer.call_args.args[2],10.32)
        self.assertEqual(r.record_warning.call_args.args[-1],1)
        self.assertFalse(r.control.waits)

    def test_refresh_preserves_source_time_and_never_rewinds_scanner_cursor(self):
        from unittest.mock import patch
        r=self.runner;r.last_scan_frame=10.1;r.last_video_frame=10.2
        with patch('legion.engine.time.monotonic',return_value=10.4),patch('legion.defeat.defeat_screen',return_value=None):
            image,plan=r.refresh_escape_plan(self.old,self.plan)
        self.assertIs(image,self.fresh);self.assertEqual(r.capture_started,10.25)
        self.assertEqual(r.last_scan_frame,10.25);self.assertEqual(r.last_video_frame,10.25)
        self.assertEqual(r.avoidance.diagnostic['steering_refreshed_from'],10.)
        r.held_joystick.release.assert_not_called()

    def test_death_modal_resolution_and_panel_change_release_without_steering(self):
        from unittest.mock import patch
        from legion.engine import RunError,SetupError
        r=self.runner
        with patch('legion.engine.time.monotonic',return_value=10.4):
            with patch('legion.defeat.defeat_screen',return_value='death'):
                self.assertIsNone(r.refresh_escape_plan(self.old,self.plan))
            r.held_joystick.release.assert_called_once();r.held_joystick.reset_mock()
            with patch('legion.defeat.defeat_screen',return_value=None):
                r.ensure_combat_screen.side_effect=RunError('menu open')
                with self.assertRaises(RunError):r.refresh_escape_plan(self.old,self.plan)
                r.held_joystick.release.assert_called_once();r.held_joystick.reset_mock()
                r.ensure_combat_screen.side_effect=lambda image:setattr(r.panel_policy,'hidden',not r.panel_policy.hidden)
                self.assertIsNone(r.refresh_escape_plan(self.old,self.plan))
                r.held_joystick.release.assert_called_once();r.held_joystick.reset_mock()
            r.live_capture.latest.return_value=(Image.new('RGB',(900,1600)),10.25)
            with self.assertRaises(SetupError):r.refresh_escape_plan(self.old,self.plan)
            r.held_joystick.release.assert_called_once()
        self.assertEqual(r.capture_started,10.)
        r.held_joystick.steer.assert_not_called()

    def test_no_new_frame_does_not_relabel_or_make_old_plan_fresh(self):
        from unittest.mock import patch
        r=self.runner;r.live_capture.latest.return_value=None
        with patch('legion.engine.time.monotonic',return_value=10.6):
            image,plan=r.refresh_escape_plan(self.old,self.plan)
        self.assertIs(image,self.old);self.assertEqual(r.capture_started,10.)
        r.held_joystick.steer.assert_not_called()

    def test_automatic_formation_rejection_withholds_input_and_releases(self):
        r=self.runner
        plan=replace(self.plan,anchor=(500,550),destination=(500,450),
                     whole_party_clear=True,automatic_target=True)
        FormationRefreshTests.follower(self.fresh,(390,840))
        r.avoidance.leader.locate.return_value=plan.anchor
        r.avoidance.update=Mock(return_value=plan);r.record_warning=Mock()
        r.dodging.points=Mock()
        with patch('legion.engine.time.monotonic',return_value=10.4),patch('legion.defeat.defeat_screen',return_value=None):
            r.observe_warning(self.old)
        r.held_joystick.release.assert_called_once()
        r.held_joystick.steer.assert_not_called();r.dodging.points.assert_not_called()
        self.assertEqual(r.record_warning.call_args.args[-1],0)
        self.assertEqual(r.capture_started,10.)

    def test_refresh_uses_configured_party_radius(self):
        r=self.runner;r.avoidance.party_radius=240
        with patch('legion.engine.time.monotonic',return_value=10.4), \
                patch('legion.defeat.defeat_screen',return_value=None), \
                patch('legion.steering.refresh_escape',return_value=(self.plan,self.view)) as refresh:
            r.refresh_escape_plan(self.old,self.plan)
        self.assertEqual(refresh.call_args.kwargs['party_radius'],240)
