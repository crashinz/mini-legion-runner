import unittest
import tempfile
import os
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from PIL import Image
from legion.navigation import MapView
from legion.avoidance import DodgePlan
from legion.positions import GoTrail, PositionController, grid_route, boss_positions, record_point, waypoint

PANEL=(.01,.57,.46,.72)


def scene():
    image=Image.new('RGB',(780,1387),(180,180,185))
    view=MapView(np.float64([[1,0,0],[0,1,0]]),np.full((1387,780),255,np.uint8),30,0,np.asarray(image))
    nav=SimpleNamespace(grid=np.ones((70,40),bool),cell_size=np.array([20,20]))
    return image,view,nav


class PositionTests(unittest.TestCase):
    def test_learned_escape_releases_to_auto_when_old_floor_is_visibly_quiet(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8);danger[650:800,300:450]=255
        controller=PositionController(None,nav,{'fight':[390,735],'escape':[500,450],'source':'Go-route'})
        controller.update(image,DodgePlan('candidate',danger,(390,735),(500,450)),view,0,warning_seen=0)
        clear=DodgePlan('clear',np.zeros_like(danger),(500,450))
        for t in (1.,1.5,2.,2.5):controller.update(image,clear,view,t)
        self.assertEqual(controller.phase,'escape')
        result=controller.update(image,clear,view,3.1)
        self.assertEqual(controller.phase,'idle');self.assertIsNone(result.destination)

    def test_fallback_does_not_reverse_back_to_preferred_route_mid_warning(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8);danger[650:800,300:450]=255
        controller=PositionController(None,nav,{'fight':[390,735],'escape':[500,450]})
        base=DodgePlan('candidate',danger,(390,735),(550,600))
        with patch('legion.positions.waypoint',return_value=None):controller.update(image,base,view,0)
        clear=DodgePlan('clear',np.zeros_like(danger),(420,700),leader_verified=True)
        with patch('legion.positions.waypoint',return_value=((550,600),view.walkable)) as route:
            result=controller.update(image,clear,view,.6)
        np.testing.assert_array_equal(route.call_args.args[4],[550,600])
        self.assertEqual(result.destination,(550,600))

    def test_clear_formation_finishes_retreat_without_chasing_old_destination(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8);danger[500:700,400:600]=255
        for follower,verified,settles in [((200,600),True,True),((220,600),True,False),((390,600),True,False),((200,600),False,False)]:
            controller=PositionController(None,nav,{'fight':[500,600],'escape':[100,500]})
            controller.update(image,DodgePlan('candidate',danger,(500,600),(100,500)),view,0)
            clear=DodgePlan('clear',np.zeros_like(danger),(200,600),party=(follower,),leader_verified=verified)
            controller.update(image,clear,view,1)
            result=controller.update(image,clear,view,2.3)
            if verified:self.assertEqual(result.state=='holding',settles)
            else:
                self.assertIsNone(result.destination)
                self.assertFalse(result.current_formation_clear)
            if settles:self.assertIsNone(result.destination)

    def test_old_offscreen_hazard_stops_steering_without_authorizing_return(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8);danger[500:700,400:600]=255
        controller=PositionController(None,nav,{'fight':[500,600],'escape':[200,500]})
        controller.update(image,DodgePlan('candidate',danger,(500,600),(200,500)),view,0,warning_seen=0)
        clear=DodgePlan('clear',np.zeros_like(danger),(200,500))
        shifted=MapView(np.float64([[1,0,1000],[0,1,0]]),view.walkable,30,0,view.background)
        for t in (6,6.5,7,7.5):
            result=controller.update(image,clear,shifted,t)
            self.assertEqual(result.state,'holding');self.assertIsNone(result.destination)
        for t in (8,9,15,60):
            result=controller.update(image,clear,shifted,t)
            self.assertEqual(result.state,'clear');self.assertIsNone(result.destination)
            self.assertEqual(controller.phase,'escape');self.assertNotEqual(result.purpose,'fight')
            self.assertTrue(controller.retreat_expired(t,hold=True))
        # A real new warning starts a fresh escape window rather than inheriting
        # the already exhausted time budget from the preceding cast.
        controller.update(image,DodgePlan('candidate',danger,(500,600),(200,500)),view,61,warning_seen=61)
        self.assertEqual(controller.phase_at,61);self.assertFalse(controller.retreat_expired(62))

    def test_new_warning_evidence_keeps_a_long_cast_escape_active(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8);danger[500:700,400:600]=255
        controller=PositionController(None,nav,{'fight':[500,600],'escape':[200,500]})
        for t in range(10):
            controller.update(image,DodgePlan('candidate',danger,(500,600),(200,500)),view,t,warning_seen=t)
            self.assertFalse(controller.retreat_expired(t,hold=True))

    def test_retained_warning_cannot_restart_expired_escape(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8);danger[500:700,400:600]=255
        controller=PositionController(None,nav,{'fight':[500,600],'escape':[200,500]})
        warning=DodgePlan('candidate',danger,(500,600),(200,500))
        controller.update(image,warning,view,0,warning_seen=0)
        for t in (6,8,9):
            result=controller.update(image,warning,view,t,warning_seen=0,observed_warning=danger)
            self.assertIsNone(result.destination)
            self.assertEqual(controller.phase_at,0)
        self.assertEqual(result.state,'clear')
        controller.update(image,warning,view,9.2,warning_seen=9.2)
        self.assertEqual(controller.phase_at,9.2)

    def test_old_failure_and_brief_gathering_cannot_cancel_current_cast(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8);danger[500:700,400:600]=255
        controller=PositionController(None,nav,{'fight':[500,600],'escape':[200,500]})
        warning=DodgePlan('candidate',danger,(500,600),(200,500))
        current=controller.update(image,warning,view,10,warning_seen=10)
        controller.input_sent(current,10)  # This cast started; only the previous cast failed.
        self.assertIs(controller.check_movement(current,13.2,2),current)
        gathering=DodgePlan('candidate',danger,(200,500),(200,500),purpose='gather')
        controller.warning_at=13
        self.assertIs(controller.check_movement(gathering,13.2,10),gathering)

    def test_arrival_stays_complete_when_character_drifts_outside_arrival_radius(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8);danger[500:700,400:600]=255
        controller=PositionController(None,nav,{'fight':[500,600],'escape':[200,500]})
        controller.update(image,DodgePlan('candidate',danger,(500,600),(200,500)),view,0)
        controller.update(image,DodgePlan('clear',np.zeros_like(danger),(200,500),leader_verified=True),view,1)
        # The leader drifts outside the waypoint radius while remaining clear
        # of the remembered hazard; this must not restart destination chasing.
        result=controller.update(image,DodgePlan('clear',np.zeros_like(danger),(140,500),leader_verified=True),view,2.3)
        self.assertEqual(result.state,'holding');self.assertIsNone(result.destination)
    def test_map_outage_does_not_spend_fight_position_input_budget(self):
        image,view,nav=scene()
        controller=PositionController(PANEL,nav,{'fight':[500,450],'escape':[500,350]},gather_enabled=True)
        plan=DodgePlan('clear',np.zeros((1387,780),np.uint8),(390,735))
        first=controller.update(image,plan,view,0)
        controller.input_sent(first,0,.3)
        self.assertIsNone(controller.update(image,plan,None,10).destination)
        self.assertIsNotNone(controller.update(image,plan,view,20).destination)
        for i in range(20):controller.input_sent(first,20+i,.3)
        self.assertIsNone(controller.update(image,plan,view,50).destination)

    def test_joystick_retreat_can_use_covered_floor_but_ground_taps_cannot(self):
        image,view,nav=scene()
        covered=Image.new('RGB',image.size,(0,0,0))
        danger=np.zeros((1387,780),np.uint8);danger[700:780,350:430]=255
        profile={'fight':[390,735],'escape':[520,480]}
        for joystick,expected in ((True,'candidate'),(False,'blocked')):
            controller=PositionController(PANEL,nav,profile,gather_enabled=joystick)
            plan=DodgePlan('blocked',danger,(390,735),mapped_ground=view.walkable)
            result=controller.update(covered,plan,view,0)
            self.assertEqual(result.state,expected)
            if joystick:
                x,y=result.destination
                self.assertTrue(view.walkable[y-11:y+12,x-11:x+12].all())

    def test_verified_automatic_escape_is_not_delayed_by_duplicate_route_search(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8);danger[650:800,300:450]=255
        controller=PositionController(PANEL,nav)
        warning=DodgePlan('candidate',danger,(390,735),(500,450))
        with patch('legion.positions.waypoint',side_effect=AssertionError('duplicate planning')):
            self.assertIs(controller.update(image,warning,view,0),warning)
        self.assertEqual(controller.phase,'escape')
        # An off-frame still requires fresh waypoint validation before followers move.
        clear=DodgePlan('clear',np.zeros_like(danger),(390,735),leader_verified=True)
        with patch('legion.positions.waypoint',return_value=None) as waypoint_mock:
            controller.update(image,clear,view,.2)
            self.assertTrue(waypoint_mock.called)

    def test_go_retreat_is_prepared_before_warning_and_survives_stationary_ui_gap(self):
        image,view,nav=scene();controller=PositionController(PANEL,nav)
        for t in range(7):
            view.screen_to_map=np.float64([[1,0,min(t,4)*50],[0,1,0]])
            controller.update(image,DodgePlan('clear',np.zeros((1387,780),np.uint8),(390,735)),view,t)
        self.assertIsNotNone(controller.prepared_profile)
        prepared=controller.prepared_profile
        # A UI/capture delay must not erase the already observed approach.
        controller.update(image,DodgePlan('clear',np.zeros((1387,780),np.uint8),(390,735)),view,10)
        danger=np.zeros((1387,780),np.uint8);danger[700:780,380:440]=255
        controller.update(image,DodgePlan('blocked',danger,(390,735)),view,10.2)
        self.assertIs(controller.profile,prepared)

    def test_preferred_route_failure_preserves_current_verified_escape(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8);danger[650:800,300:450]=255
        controller=PositionController(PANEL,nav,{'fight':[390,735],'escape':[500,450]})
        base=DodgePlan('candidate',danger,(390,735),(550,600),mapped_ground=view.walkable)
        with patch('legion.positions.waypoint',return_value=None):
            result=controller.update(image,base,view,0)
        self.assertIs(result,base)
        self.assertEqual(result.destination,(550,600))
        self.assertIn('automatic escape',result.reason)

    def test_reverse_route_uses_visible_intermediate_point_when_samples_offscreen(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8)
        plan=DodgePlan('candidate',danger,(390,735))
        # The only recorded escape sample is above the visible playfield.
        result=waypoint(image,plan,view,nav,(390,200),PANEL,danger,[(390,200),(390,735)])
        self.assertIsNotNone(result)
        self.assertGreater(result[0][1],375)
        self.assertLess(result[0][1],700)

    def test_fallback_escape_continues_during_flash_off_with_fresh_ground_check(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8);danger[650:800,300:450]=255
        controller=PositionController(PANEL,nav,{'fight':[390,735],'escape':[500,450]})
        base=DodgePlan('candidate',danger,(390,735),(550,600))
        with patch('legion.positions.waypoint',return_value=None):controller.update(image,base,view,0)
        clear=DodgePlan('clear',np.zeros_like(danger),(390,735),leader_verified=True)
        with patch('legion.positions.waypoint',side_effect=[None,((550,600),view.walkable)]):
            result=controller.update(image,clear,view,.6)
        self.assertEqual(result.destination,(550,600));self.assertIn('through the warning flash',result.reason)

    def test_saved_coordinates_survive_reopening_and_dungeon_changes(self):
        from legion.config import load, save, apply_catalog_roster
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,{'MINILEGION_DATA':folder}):
            cfg=load()
            points={'enabled':True,'fight':[1234.5,2345.6],'escape':[1600,2600]}
            cfg['boss_positions']={'f1002':{'0':points}}
            save(cfg)
            cfg=load()
            self.assertEqual(cfg['boss_positions']['f1002']['0'],points)
            apply_catalog_roster(cfg,{'id':'f1001','name':'Other','bosses':[{'name':'One'}]})
            save(cfg)
            cfg=load()
            self.assertIsNone(boss_positions(cfg,0))
            apply_catalog_roster(cfg,{'id':'S_f1002','name':'Snakebog (Hero)'})
            save(cfg)
            cfg=load()
            self.assertEqual(boss_positions(cfg,0),points)
            cfg['catalog_id']='f1002'
            self.assertEqual(boss_positions(cfg,0),points)
            cfg['boss_positions']['f1002']['0']['enabled']=False
            save(cfg)
            cfg=load()
            self.assertIsNone(boss_positions(cfg,0))
            self.assertEqual(cfg['boss_positions']['f1002']['0']['escape'],points['escape'])

    def test_three_seconds_before_arrival_ignores_stationary_fighting_time(self):
        _,view,_=scene();trail=GoTrail()
        for t in range(10):
            view.screen_to_map=np.float64([[1,0,min(t,5)*60],[0,1,0]])
            trail.observe(view,(390,735),t)
        p=trail.positions()
        self.assertEqual(p['fight'],[690,735]);self.assertEqual(p['escape'],[510,735])

    def test_short_stationary_or_interrupted_route_is_not_invented(self):
        _,view,_=scene();trail=GoTrail()
        for t in range(5):trail.observe(view,(390,735),t)
        self.assertIsNone(trail.positions())
        view.screen_to_map[0,2]=200;trail.observe(view,(390,735),10)
        self.assertIsNone(trail.positions())

    def test_grid_route_goes_around_wall_without_corner_cutting(self):
        _,_,nav=scene();nav.grid[:20,15]=False
        path=grid_route(nav,(200,200),(400,200))
        self.assertTrue(path);self.assertTrue(any(y>=400 for x,y in path))
        nav.grid[:,15]=False
        self.assertIsNone(grid_route(nav,(200,200),(400,200)))

    def test_saved_positions_are_per_boss_and_map_family(self):
        cfg={'catalog_id':'S_f1002','boss_positions':{'f1002':{'0':{'enabled':True,'fight':[1,2],'escape':[3,4]}}}}
        self.assertIsNotNone(boss_positions(cfg,0));self.assertIsNone(boss_positions(cfg,1))
        cfg['catalog_id']='f1001';self.assertIsNone(boss_positions(cfg,0))

    def test_point_teaching_uses_map_coordinates_and_rejects_controls(self):
        image,view,_=scene();view.screen_to_map[:,2]=[1000,2000]
        self.assertEqual(record_point(image,(500,500),PANEL,view),[1500,2500])
        with self.assertRaises(ValueError):record_point(image,(680,950),PANEL,view)
        with self.assertRaises(ValueError):record_point(image,(500,500),PANEL,None)

    def test_escape_holds_through_flash_and_returns_only_after_cast_window(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8);danger[650:800,300:450]=255
        profile={'fight':[390,735],'escape':[500,450]}
        controller=PositionController(PANEL,nav,profile)
        warning=DodgePlan('candidate',danger,(390,735),(500,450))
        p=controller.update(image,warning,view,0)
        self.assertEqual(p.destination,(500,450))
        clear=DodgePlan('clear',np.zeros_like(danger),(390,735),leader_verified=True)
        p=controller.update(image,clear,view,1.5)
        self.assertEqual(controller.phase,'escape');self.assertEqual(p.destination,(500,450))
        p=controller.update(image,clear,view,3.5)
        self.assertEqual(controller.phase,'escape')
        for t in (4.5,5.,5.5,6.1):p=controller.update(image,clear,view,t)
        self.assertEqual(controller.phase,'fight');self.assertEqual(p.destination,(390,735))

    def test_remembered_flash_does_not_extend_follower_hold(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8);danger[650:800,300:450]=255
        controller=PositionController(PANEL,nav,{'fight':[390,735],'escape':[500,450]})
        warning=DodgePlan('candidate',danger,(390,735),(500,450))
        controller.update(image,warning,view,0,warning_seen=0)
        controller.update(image,warning,view,2.8,warning_seen=2.8)
        controller.update(image,warning,view,3.9,warning_seen=2.8)
        self.assertEqual(controller.warning_at,2.8)
        clear=DodgePlan('clear',np.zeros_like(danger),(390,735))
        controller.update(image,clear,view,4.2,warning_seen=2.8)
        self.assertEqual(controller.phase,'escape')
        for t in (4.7,5.2,5.7,6.1):controller.update(image,clear,view,t,warning_seen=2.8)
        self.assertEqual(controller.phase,'fight')

    def test_warning_left_behind_leader_still_blocks_return(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8);danger[500:700,400:600]=255
        controller=PositionController(None,nav,{'fight':[500,600],'escape':[200,500]})
        controller.update(image,DodgePlan('candidate',danger,(500,600),(200,500)),view,0)
        clear=DodgePlan('clear',np.zeros_like(danger),(200,500))
        for t in (4,6,8,10):
            result=controller.update(image,clear,view,t,observed_warning=danger)
            self.assertEqual(controller.phase,'escape');self.assertNotEqual(result.purpose,'fight')
        for t in (10.1,10.6,11.1,11.7):controller.update(image,clear,view,t)
        self.assertEqual(controller.phase,'fight')

    def test_map_outage_or_offscreen_hazard_cannot_complete_clear_observation(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8);danger[500:700,400:600]=255
        controller=PositionController(None,nav,{'fight':[500,600],'escape':[200,500]})
        controller.update(image,DodgePlan('candidate',danger,(500,600),(200,500)),view,0)
        clear=DodgePlan('clear',np.zeros_like(danger),(200,500))
        controller.update(image,clear,view,5)
        controller.update(image,clear,None,7)
        controller.update(image,clear,view,8)
        self.assertEqual(controller.phase,'escape')
        # Missing observations cannot count as a continuously clear area.
        controller.update(image,clear,view,9.5)
        self.assertEqual(controller.phase,'escape')
        shifted=MapView(np.float64([[1,0,1000],[0,1,0]]),view.walkable,30,0,view.background)
        controller.update(image,clear,shifted,10)
        self.assertEqual(controller.phase,'escape');self.assertIsNone(controller.return_clear_since)

    def test_follower_clicks_continue_when_camera_is_stationary(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8);danger[800:950,400:550]=255
        controller=PositionController(PANEL,nav,{'fight':[400,700],'escape':[390,500]})
        plan=DodgePlan('candidate',danger,(390,500),(390,500))
        self.assertEqual(controller.update(image,plan,view,0).destination,(390,500))
        self.assertEqual(controller.update(image,plan,view,.7).destination,(390,500))

    def test_lost_map_and_occluded_ground_never_reuse_old_click(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8)
        controller=PositionController(PANEL,nav,{'fight':[500,500],'escape':[500,450]})
        plan=DodgePlan('clear',danger,(390,735))
        self.assertIsNone(controller.update(image,plan,None,0).destination)
        hidden=Image.new('RGB',image.size,'black')
        self.assertIsNone(controller.update(hidden,plan,view,1).destination)

    def test_warning_inside_recorded_retreat_uses_farther_back_point(self):
        image,view,nav=scene();danger=np.zeros((1387,780),np.uint8);danger[550:780,350:500]=255
        controller=PositionController(PANEL,nav,{'fight':[390,735],'escape':[500,520],
            'route':[[500,350],[500,400],[500,450],[500,520],[390,735]],'source':'Go-route'})
        plan=DodgePlan('candidate',danger,(390,735),(200,500))
        p=controller.update(image,plan,view,0)
        self.assertEqual(p.destination[0],500)
        self.assertLess(p.destination[1],400)  # Continue past the old nominal safe point.

    def test_go_travel_requires_recent_meaningful_movement(self):
        trail=GoTrail()
        self.assertFalse(trail.moving(10))
        trail.samples=[(8.,np.array([0.,0.])),(9.5,np.array([75.,0.]))]
        self.assertTrue(trail.moving(10))
        self.assertFalse(trail.moving(11))
        trail.samples=[(9.,np.array([70.,0.])),(9.5,np.array([75.,0.]))]
        self.assertFalse(trail.moving(10))


if __name__=='__main__':unittest.main()
