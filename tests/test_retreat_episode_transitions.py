"""A quiet source gap can separate threats before an old route has expired.

Known perception feeds the real Runner/controllers. Joystick contacts change
the simulated party and camera; accepted starts and watchdog releases, rather
than assigned retry counters, establish the exhausted old episode.
"""
import unittest

import numpy as np

from test_avoidance_transitions import RetreatWorld


class RetreatEpisodeTransitionTests(unittest.TestCase):
    def exhausted_retreat(self, confirmations=None):
        world = RetreatWorld(self)
        # Eight bounded450ms contacts still provide enough observed motion to
        # distinguish retry-budget exhaustion from a stationary failed retreat.
        world.motion_scale = .3
        # Verified map geometry remains available, but the old warning floor
        # is not visible enough to authorize an early return to Auto.
        world.floor_visible = False
        world.use_source_confirmation(10.)
        initial_leader = world.leader.copy()
        for i in range(8):
            if confirmations is not None:
                if confirmations[i] != world.confirmation:
                    x, y = world.leader
                    world.hazard_bounds = (x - 60., y - 85., x + 60., y + 75.)
                world.confirmation = confirmations[i]
            plan = world.step()
            self.assertEqual(plan.state, 'candidate')
            self.assertTrue(world.hold.active)
            self.assertGreater(np.linalg.norm(world.direction), 0.)
            self.assertEqual(world.runner.dodging.attempts, i + 1)
            self.assertEqual(world.runner.positioning.phase_at, 10.)
            self.assertEqual(world.runner.positioning.input_episode_at, 10.)
            # Each genuine contact moves the formation, then its independent
            # freshness watchdog releases it before another accepted start.
            world.advance(.7)
            self.assertFalse(world.hold.active)
            np.testing.assert_array_equal(world.direction, [0., 0.])
        self.assertEqual(sum(action == 0 for _, action, *_ in world.touches), 8)
        self.assertEqual(sum(action == 1 for _, action, *_ in world.touches), 8)
        self.assertGreater(np.linalg.norm(world.leader - initial_leader), 100.)
        self.assertTrue(any('Movement observed:' in line for line in world.logs))
        self.assertIsNone(world.runner.movement.unverified_since)
        self.assertIsNone(world.runner.positioning.steering_stopped_at)
        self.assertLess(world.now - world.runner.positioning.phase_at, 6.)
        return world

    def cue_at_current_party(self, world, captured):
        x, y = world.leader
        world.hazard_bounds = (x - 60., y - 85., x + 60., y + 75.)
        world.warning = True
        world.confirmation = captured
        return world.step()

    def test_fresh_cue_after_source_gap_starts_escape_before_old_phase_expires(self):
        world = self.exhausted_retreat()
        old_source = world.runner.positioning.warning_at
        self.assertGreaterEqual(world.now - old_source, 2.5)
        before = len(world.touches)

        plan = self.cue_at_current_party(world, world.now)

        self.assertEqual(plan.state, 'candidate')
        self.assertTrue(world.hold.active, 'Fresh warning inherited the exhausted old retry budget')
        self.assertEqual(world.runner.positioning.phase_at, 10., 'Input permission must not prolong the old retreat')
        self.assertEqual(world.runner.positioning.input_episode_at, world.now)
        self.assertEqual(world.runner.positioning.warning_at, world.now)
        self.assertEqual(world.runner.dodging.attempts, 1)
        self.assertTrue(world.hold.active)
        self.assertGreater(np.linalg.norm(world.direction), 0.)
        sent = world.touches[before:]
        self.assertEqual([action for _, action, *_ in sent], [0, 2])
        self.assertNotEqual(sent[0][2:], sent[1][2:])
        self.assertEqual(world.runner.first_warning_input_at, world.now)
        self.assertEqual(world.runner.positioning.last_escape_input, world.now)

    def test_later_render_of_retained_source_cannot_refill_exhausted_budget(self):
        world = self.exhausted_retreat()
        before = len(world.touches)

        plan = self.cue_at_current_party(world, 10.)

        self.assertEqual(plan.state, 'candidate')
        self.assertEqual(world.runner.positioning.phase_at, 10.)
        self.assertEqual(world.runner.positioning.input_episode_at, 10.)
        self.assertEqual(world.runner.positioning.warning_at, 10.)
        self.assertEqual(world.runner.dodging.attempts, 8)
        self.assertEqual(world.touches[before:], [])
        self.assertFalse(world.hold.active)
        self.assertIsNone(world.runner.first_warning_input_at)

    def test_subgap_flashes_keep_one_episode_and_its_eight_start_cap(self):
        # Every source gap is below 2.5s despite a 5.6s total retreat. The
        # final new flash must not receive a new budget merely for being new.
        world = self.exhausted_retreat([10., 10., 10., 12.1, 12.1, 12.1, 14.2, 14.2])
        before = len(world.touches)
        self.assertLess(world.now - world.runner.positioning.warning_at, 2.5)

        plan = self.cue_at_current_party(world, world.now)

        self.assertEqual(plan.state, 'candidate')
        self.assertEqual(world.runner.positioning.phase_at, 10.)
        self.assertEqual(world.runner.positioning.input_episode_at, 10.)
        self.assertEqual(world.runner.positioning.warning_at, world.now)
        self.assertEqual(world.runner.dodging.attempts, 8)
        self.assertEqual(world.touches[before:], [])
        self.assertFalse(world.hold.active)

    def test_delayed_new_source_uses_source_gap_not_consumption_gap(self):
        world = self.exhausted_retreat([10., 10., 10., 12.1, 12.1, 12.1, 12.1, 12.1])
        old_source = world.runner.positioning.warning_at
        captured = old_source + 2.4
        self.assertGreater(world.now - old_source, 2.5)
        self.assertLess(captured - old_source, 2.5)
        before = len(world.touches)

        plan = self.cue_at_current_party(world, captured)

        self.assertEqual(plan.state, 'candidate')
        self.assertEqual(world.runner.positioning.phase_at, 10.)
        self.assertEqual(world.runner.positioning.input_episode_at, 10.)
        self.assertEqual(world.runner.positioning.warning_at, captured)
        self.assertEqual(world.runner.dodging.attempts, 8)
        self.assertEqual(world.touches[before:], [])
        self.assertFalse(world.hold.active)

    def test_out_of_order_retained_source_cannot_create_a_later_false_gap(self):
        world = self.exhausted_retreat([10., 10., 10., 12.1, 12.1, 12.1, 12.1, 12.1])
        latest_source = world.runner.positioning.warning_at
        before = len(world.touches)
        self.cue_at_current_party(world, 10.)
        after_retained_source = world.runner.positioning.warning_at
        # An out-of-order retained source must not turn this <2.5s source
        # gap into a new episode and bypass the eight accepted-start cap.
        self.cue_at_current_party(world, latest_source + 2.4)

        self.assertFalse(world.hold.active, 'Rewound source clock fabricated a new episode')
        self.assertEqual(world.touches[before:], [])
        self.assertEqual(after_retained_source, latest_source)
        self.assertEqual(world.runner.positioning.phase_at, 10.)
        self.assertEqual(world.runner.positioning.input_episode_at, 10.)
        self.assertEqual(world.runner.dodging.attempts, 8)


if __name__ == '__main__':
    unittest.main()
