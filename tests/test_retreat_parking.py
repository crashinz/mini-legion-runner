"""Current observed clearance, not arrival/expiry, authorizes a brief park."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from legion.avoidance import DodgePlan
from legion.positions import PositionController
from legion.steering import refresh_escape
from test_positions import scene


class RetreatParkingTests(unittest.TestCase):
    def controller(self):
        image, view, nav = scene()
        danger = np.zeros_like(view.walkable)
        danger[500:700, 400:600] = 255
        controller = PositionController(None, nav,
            {'fight': [500, 600], 'escape': [100, 500]}, party_radius=140)
        first = controller.update(image, DodgePlan('candidate', danger, (500, 600),
            (100, 500), leader_verified=True), view, 10., warning_seen=10.)
        controller.input_sent(first, 10.)
        return image, view, danger, controller

    def clear(self, danger, follower=(200, 600), verified=True):
        return DodgePlan('clear', np.zeros_like(danger), (200, 600),
            party=(follower,), leader_verified=verified)

    def test_settled_recent_observed_formation_carries_current_park_evidence(self):
        image, view, danger, controller = self.controller()
        clear = self.clear(danger)
        controller.update(image, clear, view, 10.1)
        parked = controller.update(image, clear, view, 11.4)
        self.assertEqual((parked.state, parked.purpose), ('holding', 'wait'))
        self.assertTrue(parked.current_formation_clear)
        self.assertTrue(parked.leader_verified)
        self.assertIs(parked.mapped_ground, view.walkable)
        np.testing.assert_array_equal(parked.danger, danger)
        self.assertFalse(parked.whole_party_clear, 'Target-clearance field must not be relabeled as arrival')
        self.assertEqual(controller.warning_at, 10.)

    def test_old_unverified_or_exposed_formation_never_authorizes_parking(self):
        for problem in ('old-source', 'leader', 'follower', 'map', 'never-sent'):
            with self.subTest(problem=problem):
                image, view, danger, controller = self.controller()
                clear = self.clear(danger)
                controller.update(image, clear, view, 10.1)
                if problem == 'leader':clear.leader_verified = False
                if problem == 'follower':clear.party = ((390, 600),)
                if problem == 'never-sent':controller.last_escape_input = None
                result = controller.update(image, clear, None if problem == 'map' else view,
                    12.5 if problem == 'old-source' else 11.4)
                self.assertFalse(result.current_formation_clear)
                self.assertNotEqual(result.purpose, 'wait')

    def test_failed_or_expired_retreat_is_observation_only(self):
        image, view, danger, controller = self.controller()
        clear = self.clear(danger)
        # Even an earlier projected target-clear flag cannot certify the
        # present formation after a failed movement observation.
        clear.whole_party_clear = True
        stopped = controller.check_movement(clear, 13., 10.)
        self.assertEqual(stopped.state, 'holding')
        self.assertFalse(stopped.current_formation_clear)
        self.assertFalse(stopped.leader_verified)
        self.assertNotEqual(stopped.purpose, 'wait')
        expired = controller.update(image, clear, view, 19.)
        self.assertFalse(expired.current_formation_clear)
        self.assertNotEqual(expired.purpose, 'wait')
        self.assertIsNone(expired.destination)

    def test_waypoints_preserve_verified_leader_requirement_during_refresh(self):
        for fallback in (False, True):
            for verified in (False, True):
                with self.subTest(fallback=fallback, verified=verified):
                    image, view, danger, controller = self.controller()
                    clear = self.clear(danger, verified=verified)
                    waypoint = ((200, 400), view.walkable)
                    returns = [None, waypoint] if fallback else [waypoint]
                    with patch('legion.positions.waypoint', side_effect=returns):
                        routed = controller.update(image, clear, view, 10.1)
                    if not verified:
                        self.assertIsNone(routed.destination)
                        self.assertNotEqual(routed.state,'candidate')
                        continue
                    self.assertEqual(routed.state, 'candidate')
                    self.assertEqual(routed.leader_verified, verified)
                    leader = Mock()
                    leader.locate.return_value = None
                    diagnostic = {}
                    refreshed = refresh_escape(image, routed, view, 10.1, image.copy(),
                        10.2, None, leader, (.5, .53), diagnostic,
                        validated_view=lambda *args: view)
                    self.assertIsNone(refreshed)
                    self.assertEqual(diagnostic['steering_refresh_blocked'], 'leader coordinates unverified')

    def test_initial_confirmed_warning_keeps_existing_unverified_anchor_behavior(self):
        image, view, danger, controller = self.controller()
        controller.profile=None
        initial=DodgePlan('candidate',danger,(500,600),(200,400),
                         mapped_ground=view.walkable,screen_to_map=view.screen_to_map,
                         leader_verified=False)
        controller.phase='idle'
        routed=controller.update(image,initial,view,10.1,warning_seen=10.1)
        self.assertIs(routed,initial)
        self.assertEqual(routed.destination,(200,400))


if __name__ == '__main__':
    unittest.main()
