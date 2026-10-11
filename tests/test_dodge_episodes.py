"""Retry budgets belong to retreat episodes, not the lifetime of combat."""
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

from legion.avoidance import DodgeController, DodgePlan
from legion.navigation import MapView
from legion.positions import PositionController


class DodgeEpisodeTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new('RGB', (780, 1387), (160, 150, 130))
        self.ground = np.full((1387, 780), 255, np.uint8)
        self.plan = DodgePlan('candidate', np.zeros_like(self.ground),
            (390, 700), (400, 550), mapped_ground=self.ground)
        self.controller = DodgeController(None)

    def points(self, now, *, episode=10., continuation=False, plan=None, captured=None):
        return self.controller.points(self.image, plan or self.plan, now,
            now if captured is None else captured, continuation=continuation,
            episode=episode)

    def exhaust(self):
        for now in range(10, 18):
            self.assertEqual(len(self.points(now)), 2)
        self.assertEqual(self.controller.attempts, 8)

    def test_new_episode_can_start_after_checking_without_three_clear_frames(self):
        self.exhaust()
        waiting = DodgePlan('checking', self.plan.danger, self.plan.anchor)
        for now in range(18, 30):
            self.assertEqual(self.points(now, plan=waiting), [])
        self.assertEqual(len(self.points(30, episode=30.)), 2)
        self.assertEqual(self.controller.attempts, 1)

    def test_new_frames_of_same_episode_do_not_refill_budget(self):
        self.exhaust()
        for now in (18., 20., 30., 60.):
            self.assertEqual(self.points(now), [])
        self.assertEqual(self.controller.attempts, 8)

    def test_new_episode_still_has_cooldown_and_eight_start_limit(self):
        self.exhaust()
        self.assertEqual(len(self.points(30, episode=30.)), 2)
        self.assertEqual(self.points(30.2, episode=30.), [])
        for now in range(31, 38):
            self.assertEqual(len(self.points(now, episode=30.)), 2)
        self.assertEqual(self.points(38, episode=30.), [])

    def test_stale_or_non_candidate_episode_cannot_reset_budget(self):
        self.exhaust()
        self.assertEqual(self.points(30, episode=30., captured=28.), [])
        waiting = DodgePlan('holding', self.plan.danger, self.plan.anchor)
        self.assertEqual(self.points(30, episode=30., plan=waiting), [])
        self.assertEqual(self.points(30), [])
        self.assertEqual(self.controller.attempts, 8)

    def test_gather_held_updates_do_not_consume_new_contact_budget(self):
        self.plan.purpose = 'gather'
        self.plan.leader_verified = True
        self.plan.gather_direction = (0, -1)
        self.assertEqual(len(self.points(10)), 1)
        for i in range(1, 13):
            self.assertEqual(len(self.points(10 + i * .1, continuation=True)), 1)
        self.assertEqual(self.controller.attempts, 1)
        self.assertEqual(len(self.points(12)), 1)
        self.assertEqual(self.controller.attempts, 2)

    def test_escape_held_updates_keep_existing_start_budget(self):
        self.exhaust()
        self.assertEqual(len(self.points(17.1, continuation=True)), 2)
        self.assertEqual(self.controller.attempts, 8)
        self.assertEqual(self.points(18), [])

    def test_only_new_source_rearming_positioning_creates_new_budget(self):
        view = MapView(np.float64([[1, 0, 0], [0, 1, 0]]), self.ground,
            30, 0., np.asarray(self.image))
        nav = SimpleNamespace(grid=np.ones((70, 40), bool), cell_size=np.array([20, 20]))
        positioning = PositionController(None, nav)
        self.plan.danger[650:750, 330:450] = 255
        for i in range(8):
            now = 10. + i * .5
            plan = positioning.update(self.image, self.plan, view, now, warning_seen=10.)
            self.assertEqual(positioning.phase_at, 10.)
            self.assertEqual(len(self.points(now, plan=plan, episode=positioning.phase_at)), 2)
        expired = positioning.update(self.image, self.plan, view, 16.1,
            warning_seen=10., observed_warning=self.plan.danger)
        self.assertIsNone(expired.destination)
        self.assertEqual(positioning.phase_at, 10.)
        self.assertEqual(self.points(16.1, plan=expired, episode=positioning.phase_at), [])
        self.assertEqual(self.controller.attempts, 8)
        renewed = positioning.update(self.image, self.plan, view, 16.2, warning_seen=16.2)
        self.assertEqual(positioning.phase_at, 16.2)
        self.assertEqual(len(self.points(16.2, plan=renewed, episode=positioning.phase_at)), 2)
        self.assertEqual(self.controller.attempts, 1)


if __name__ == '__main__':
    unittest.main()
