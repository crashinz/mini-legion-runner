"""Recorded retreat preferences do not authorize a forced fighting position."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from legion.avoidance import DodgePlan, choose_destination
from legion.config import assets
from legion.navigation import MapNavigator
from legion.positions import PositionController, boss_positions, grid_route, _recorded_retreats
from test_positions import scene


def profile(**changes):
    result=dict(enabled=True, escape_only=True, escape=[500, 450],
                escape_options=[], source='Recorded retreat')
    result.update(changes)
    return result


def warning(anchor=(390, 735), party=()):
    danger=np.zeros((1387, 780), np.uint8)
    danger[650:800, 300:450]=255
    return DodgePlan('candidate', danger, anchor, (550, 600), party=party, leader_verified=True)


class EscapeOnlyProfileTests(unittest.TestCase):
    def test_recorded_moonclaw_points_are_mapped_for_normal_and_hero(self):
        nav=MapNavigator(assets()/'navigation'/'moonclaw.npz')
        expected={0: ([4110, 2910], [[4770, 2790], [3690, 3090]]),
                  4: ([6150, 3330], [[7110, 2910], [1410, 3150]])}
        for catalog in ('f1004', 'S_f1004'):
            for index, (escape, options) in expected.items():
                row=boss_positions({'catalog_id': catalog}, index)
                self.assertTrue(row['escape_only'])
                self.assertEqual(row['escape'], escape)
                self.assertEqual(row['escape_options'], options)
                self.assertNotIn('route', row)
                self.assertNotIn('fight', row)
                for point in [escape]+options:
                    x,y=np.floor(np.array(point)/nav.cell_size).astype(int)
                    self.assertTrue(nav.grid[y,x], point)
        # The previous Garr area is a distant independent destination. Verify
        # the real map supplies a bent walkable route, not a fabricated segment
        # or a short-distance admission rule that silently disables this option.
        route=grid_route(nav, [6390, 3510], [1410, 3150])
        self.assertIsNotNone(route)
        self.assertGreater(len(route), 50)
        np.testing.assert_array_equal(route[-1], [1410, 3150])
        self.assertGreater(np.ptp(np.asarray(route)[:,1]), 500)
        for point in route:
            x,y=np.floor(np.array(point)/nav.cell_size).astype(int)
            self.assertTrue(nav.grid[y,x])

    def test_bundled_fallback_is_shared_by_normal_and_hero_without_mutation(self):
        rows={'f1004': {'0': profile(escape_options=[[200, 450]])}}
        with patch('legion.positions._recorded_retreats', return_value=rows):
            for catalog in ('f1004', 'S_f1004'):
                cfg={'catalog_id': catalog}
                before=copy.deepcopy(cfg)
                found=boss_positions(cfg, 0)
                self.assertEqual(found, rows['f1004']['0'])
                self.assertNotIn('fight', found)
                self.assertNotIn('route', found)
                found['escape'][0]=0
                self.assertEqual(rows['f1004']['0']['escape'], [500, 450])
                self.assertEqual(cfg, before)
            self.assertIsNone(boss_positions({'catalog_id': 'f1004'}, 1))
            self.assertIsNone(boss_positions({'catalog_id': 'unknown'}, 0))
            self.assertIsNone(boss_positions({'catalog_id': 'f1003'}, 0))

    def test_explicit_user_positions_disable_and_incomplete_edit_take_precedence(self):
        saved=dict(enabled=True, fight=[390, 735], escape=[300, 450])
        with patch('legion.positions._recorded_retreats') as bundled:
            for row, expected in ((saved, saved), ({'enabled': False}, None),
                                  ({'enabled': True, 'escape': [500, 450]}, None),
                                  (None, None)):
                cfg={'catalog_id': 'S_f1004', 'boss_positions': {'f1004': {'0': row}}}
                self.assertEqual(boss_positions(cfg, 0), expected)
            bundled.assert_not_called()

    def test_bundled_asset_cannot_invent_fight_or_observed_route(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'navigation';path.mkdir()
            data={'profiles': {'f1004': {'0': profile(), '1': profile(escape_only=False),
                    '2': profile(route=[[10, 20], [30, 40]]),
                    '3': profile(escape_options=[[float('nan'), 20]])}}}
            (path/'moonclaw-retreats.json').write_text(json.dumps(data), encoding='utf8')
            _recorded_retreats.cache_clear()
            try:
                with patch('legion.positions.assets', return_value=Path(folder)):
                    self.assertIsNotNone(boss_positions({'catalog_id': 'f1004'}, 0))
                    for index in (1, 2, 3):
                        self.assertIsNone(boss_positions({'catalog_id': 'f1004'}, index))
            finally:
                _recorded_retreats.cache_clear()


class EscapeOnlyActionTests(unittest.TestCase):
    def mapped_context(self, cell, threatened=()):
        image, _, _=scene()
        nav=MapNavigator(assets()/'navigation'/'moonclaw.npz')
        # Synthetic registered view: the anchor maps to the independently
        # observed minimap cell. A 2x map scale keeps both nearby alternatives
        # visible for the hazard controls; the remote Garr endpoint is offscreen.
        anchor=(390, 735)
        origin=(np.array(cell)+.5)*nav.cell_size
        matrix=np.float64([[2,0,origin[0]-2*anchor[0]],
                           [0,2,origin[1]-2*anchor[1]]])
        view=nav.project(matrix,(30,0),image.size,'synthetic-registered-view')
        view.background=np.asarray(image)
        danger=np.zeros_like(view.walkable)
        danger[715:755,370:410]=255
        for point in threatened:
            x,y=np.rint((np.asarray(point)-matrix[:,2])/2).astype(int)
            danger[max(0,y-20):min(image.height,y+21),max(0,x-20):min(image.width,x+21)]=255
        plan=DodgePlan('candidate',danger,anchor,(300,550),leader_verified=True)
        return image,view,nav,plan

    def test_outside_caluso_prefers_nearby_recorded_western_escape(self):
        image,view,nav,plan=self.mapped_context((106,57))
        controller=PositionController(None,nav,boss_positions({'catalog_id':'S_f1004'},4),party_radius=45)
        with patch('legion.positions.grid_route',wraps=grid_route) as route:
            result=controller.update(image,plan,view,0,warning_seen=0)
        np.testing.assert_array_equal(route.call_args.args[2],[6150,3330])
        self.assertEqual(result.state,'candidate')
        self.assertLess(result.destination[0],plan.anchor[0])
        self.assertFalse(controller.escape_fallback)

    def test_inside_caluso_prefers_nearby_recorded_eastern_escape(self):
        image,view,nav,plan=self.mapped_context((111,48))
        controller=PositionController(None,nav,boss_positions({'catalog_id':'f1004'},4),party_radius=45)
        with patch('legion.positions.grid_route',wraps=grid_route) as route:
            result=controller.update(image,plan,view,0,warning_seen=0)
        np.testing.assert_array_equal(route.call_args.args[2],[7110,2910])
        self.assertEqual(result.state,'candidate')
        self.assertGreater(result.destination[0],plan.anchor[0])
        self.assertFalse(controller.escape_fallback)

    def test_both_caluso_nearby_points_threatened_considers_garr_via_real_route(self):
        image,view,nav,plan=self.mapped_context((111,48),([6150,3330],[7110,2910]))
        controller=PositionController(None,nav,boss_positions({'catalog_id':'f1004'},4),party_radius=45)
        with patch('legion.positions.grid_route',wraps=grid_route) as route:
            result=controller.update(image,plan,view,0,warning_seen=0)
        np.testing.assert_array_equal(route.call_args.args[2],[1410,3150])
        self.assertNotIn('route',controller.profile)
        # Only a local checked waypoint (or the existing automatic fallback)
        # can be returned; the far world destination is never a screen input.
        self.assertNotEqual(result.destination,(1410,3150))
        if result.destination is not None:
            self.assertLessEqual(np.linalg.norm(np.array(result.destination)-plan.anchor),450)

    def test_explicit_fight_profile_retains_ordered_escape_preference(self):
        image,view,nav=scene()
        explicit=profile(escape_only=False,fight=[390,735],escape=[200,450],
                         escape_options=[[500,450]])
        controller=PositionController(None,nav,explicit,party_radius=45)
        with patch('legion.positions.grid_route',wraps=grid_route) as route:
            controller.update(image,warning(),view,0,warning_seen=0)
        np.testing.assert_array_equal(route.call_args.args[2],[200,450])

    def test_grom_recorded_contexts_choose_opposite_currently_usable_endpoints(self):
        # Anchors are independently read minimap cells from12315741.5s and
        #12471939s. Warning regions below are explicit synthetic controls,
        # not reconstructed footage masks. In the old context proximity alone
        # slightly favors east, so threat geometry must rule it out to go west.
        for cell, threatened, expected in [((74,47),([4770,2790],),[4110,2910]),
                                          ((77,47),(),[4770,2790])]:
            with self.subTest(cell=cell):
                image,view,nav,plan=self.mapped_context(cell,threatened)
                if not threatened:
                    plan.danger.fill(0)
                    plan.danger[780:900,260:360]=255  # Lower-left current threat.
                controller=PositionController(None,nav,boss_positions({'catalog_id':'f1004'},0),party_radius=45)
                with patch('legion.positions.grid_route',wraps=grid_route) as route:
                    result=controller.update(image,plan,view,0,warning_seen=0)
                np.testing.assert_array_equal(route.call_args.args[2],expected)
                self.assertEqual(result.state,'candidate')
                self.assertFalse(controller.escape_fallback)
                self.assertEqual(result.destination[0]<plan.anchor[0],expected==[4110,2910])

    def test_quiet_start_does_not_force_a_fight_position(self):
        image, view, nav=scene()
        controller=PositionController(None, nav, profile())
        clear=DodgePlan('clear', np.zeros_like(view.walkable), (390, 735))
        with patch('legion.positions.waypoint') as route:
            for at in (0, 5, 20):
                self.assertIs(controller.update(image, clear, view, at), clear)
            route.assert_not_called()
        self.assertEqual(controller.phase, 'idle')
        self.assertIsNone(clear.destination)

    def test_real_warning_routes_to_currently_verified_escape_without_recorded_segments(self):
        image, view, nav=scene()
        controller=PositionController(None, nav, profile())
        plan=warning()
        with patch('legion.positions.grid_route', wraps=grid_route) as route:
            result=controller.update(image, plan, view, 10, warning_seen=9.9)
        self.assertEqual(result.state, 'candidate')
        self.assertEqual(result.destination, (500, 450))
        self.assertEqual(result.purpose, 'escape')
        np.testing.assert_array_equal(route.call_args.args[2], [500, 450])
        self.assertEqual(controller.warning_at, 9.9)
        self.assertEqual(controller.escape_source_at, 9.9)
        self.assertIs(result.mapped_ground, view.walkable)

    def test_warning_over_preferred_point_uses_independent_previous_destination(self):
        image, view, nav=scene()
        controller=PositionController(None, nav, profile(escape=[400, 700],
                                                        escape_options=[[500, 450]]))
        with patch('legion.positions.grid_route', wraps=grid_route) as route:
            result=controller.update(image, warning(), view, 0, warning_seen=0)
        self.assertEqual(result.destination, (500, 450))
        np.testing.assert_array_equal(route.call_args.args[2], [500, 450])
        self.assertNotIn('route', controller.profile)

    def test_blocked_route_falls_back_without_reversing_within_same_threat(self):
        image, view, nav=scene()
        controller=PositionController(None, nav, profile())
        plan=warning()
        with patch('legion.positions.grid_route', return_value=None):
            result=controller.update(image, plan, view, 10, warning_seen=10)
        self.assertIs(result, plan)
        self.assertTrue(controller.escape_fallback)
        first_phase=controller.phase_at
        with patch('legion.positions.grid_route', wraps=grid_route) as route:
            result=controller.update(image, warning(), view, 10.5, warning_seen=10.5)
        # Automatic fallback remains the verified planner's current target;
        # there is no reversal to the now-reachable recorded destination.
        self.assertEqual(result.destination, (550, 600))
        route.assert_not_called()
        self.assertEqual(controller.phase_at, first_phase)
        self.assertTrue(controller.escape_fallback)

    def test_blocked_original_plan_never_fabricates_an_automatic_destination(self):
        image, view, nav=scene()
        controller=PositionController(None, nav, profile())
        plan=warning();plan.state='blocked';plan.destination=None
        with patch('legion.positions.grid_route', return_value=None):
            result=controller.update(image, plan, view, 0, warning_seen=0)
        self.assertEqual(result.state, 'blocked')
        self.assertIsNone(result.destination)

    def test_quiet_floor_releases_auto_without_returning_to_fight(self):
        image, view, nav=scene()
        controller=PositionController(None, nav, profile())
        controller.update(image, warning(), view, 0, warning_seen=0)
        clear=DodgePlan('clear', np.zeros_like(view.walkable), (500, 450), leader_verified=True)
        for at in (1, 1.5, 2, 2.5):
            controller.update(image, clear, view, at)
        result=controller.update(image, clear, view, 3.1)
        self.assertEqual(controller.phase, 'idle')
        self.assertIsNone(result.destination)
        self.assertIsNone(controller.auto_goal)

    def test_later_warning_rechecks_preference_and_current_followers(self):
        image, view, nav=scene()
        controller=PositionController(None, nav, profile())
        with patch('legion.positions.grid_route', return_value=None):
            controller.update(image, warning(), view, 10, warning_seen=10)
        # A new source-separated warning cannot inherit the previous automatic
        # fallback. The leader reaches the preferred point but a fresh follower
        # remains in danger, requiring the existing formation planner.
        fresh=warning(anchor=(500, 450), party=((390, 735),))
        with patch('legion.positions.choose_destination', wraps=choose_destination) as choose:
            result=controller.update(image, fresh, view, 13, warning_seen=13)
        self.assertEqual(controller.phase_at, 10)  # No route-timer renewal.
        self.assertEqual(controller.input_episode_at, 13)
        self.assertEqual(controller.warning_at, 13)
        choose.assert_called_once()
        self.assertEqual(choose.call_args.args[4], fresh.party)
        self.assertEqual(result.party, fresh.party)
        self.assertEqual(result.state, 'candidate')
        self.assertTrue(result.automatic_target)
        self.assertNotEqual(result.destination, fresh.anchor)

    def test_older_source_cannot_reselect_preference_or_renew_warning_clock(self):
        image, view, nav=scene()
        controller=PositionController(None, nav, profile())
        with patch('legion.positions.grid_route', return_value=None):
            controller.update(image, warning(), view, 10, warning_seen=10)
        result=controller.update(image, warning(), view, 10.2, warning_seen=9)
        self.assertTrue(controller.escape_fallback)
        self.assertEqual(controller.warning_at, 10)
        self.assertEqual(controller.phase_at, 10)
        self.assertEqual(controller.input_episode_at, 10)
        self.assertEqual(result.destination, (550, 600))


if __name__=='__main__':
    unittest.main()
