"""An unsent retreat's deadline starts with its pixels, not delayed planning."""
import unittest
from unittest.mock import patch

import numpy as np

from test_avoidance_transitions import RetreatWorld


class UnstartedRetreatSourceTests(unittest.TestCase):
    def delayed_retreat(self):
        world = RetreatWorld(self)
        world.advance(21.297 - world.now)
        world.floor_visible = False
        world.joystick_visible = False
        world.use_source_confirmation(20.8)
        world.step()
        self.assertEqual(world.runner.positioning.warning_at, 20.8)
        self.assertAlmostEqual(world.runner.positioning.phase_at, 21.297)
        self.assertEqual(world.touches, [])
        self.assertIsNone(world.runner.movement.pending)
        world.warning = False
        world.mapped = False
        return world

    def restore(self, world, at):
        world.advance(at - world.now)
        world.mapped = True
        world.joystick_visible = True
        return world.step()

    def test_delayed_phase_cannot_start_old_warning_after_source_deadline(self):
        # Recorded Ed Van ordering: source20.8, phase21.297, first attempted
        # contact23.89. Source age exceeds3s while phase age is only2.593s.
        world = self.delayed_retreat()
        world.advance(23.5 - world.now)
        world.step()
        restored = self.restore(world, 23.89)

        self.assertEqual(world.touches, [], 'Delayed planning granted an old warning a late first contact')
        self.assertIsNone(restored.destination)
        self.assertFalse(world.hold.active, 'A never-started route must not begin a centred hold')
        self.assertIsNone(world.runner.positioning.last_escape_input)
        self.assertIsNotNone(world.runner.positioning.steering_stopped_at)
        self.assertAlmostEqual(world.runner.positioning.phase_at, 21.297)

    def test_before_source_deadline_start_and_observed_progress_keep_their_window(self):
        world = self.delayed_retreat()
        initial = world.leader.copy()
        plan = self.restore(world, 23.7)
        self.assertIsNotNone(plan.destination)
        self.assertEqual([action for _, action, *_ in world.touches], [0, 2])
        self.assertGreater(np.linalg.norm(world.direction), 0.)
        for _ in range(4):
            world.advance(.2)
            world.step()

        self.assertGreater(world.now - 20.8, 3.)
        self.assertGreater(np.linalg.norm(world.leader - initial), 50.)
        self.assertTrue(any('Movement observed:' in line for line in world.logs))
        self.assertIsNone(world.runner.positioning.steering_stopped_at)
        self.assertIsNone(world.runner.movement.unverified_since)

    def test_fresh_unmapped_source_vetoes_cutoff_but_repeated_old_source_does_not(self):
        for source, may_start in ((20.8, False), (23.7, True)):
            with self.subTest(source=source):
                world = self.delayed_retreat()
                old_hazard = world.runner.positioning.hazard.copy()
                world.confirmation = source
                world.advance(23.85 - world.now)
                world.step()
                self.assertEqual(world.runner.positioning.warning_at, 20.8)
                np.testing.assert_array_equal(world.runner.positioning.hazard, old_hazard)
                self.restore(world, 23.89)

                self.assertEqual(world.hold.active, may_start)
                self.assertEqual(sum(action == 0 for _, action, *_ in world.touches), int(may_start))
                if may_start:
                    self.assertGreater(np.linalg.norm(world.direction), 0.)
                else:
                    self.assertEqual(world.touches, [])

    def test_failed_final_refresh_cannot_grant_more_time_on_later_success(self):
        world = self.delayed_retreat()
        world.advance(23.85 - world.now)
        world.mapped = True
        world.joystick_visible = True
        # This boundary represents a fresh-frame registration/route rejection:
        # it withholds dispatch and returns before check_movement runs.
        with patch.object(world.runner, 'refresh_escape_plan', return_value=None):
            world.step()
        self.assertEqual(world.touches, [])
        self.assertIsNone(world.runner.positioning.steering_stopped_at)
        restored = self.restore(world, 23.89)

        self.assertEqual(world.touches, [], 'Successful refresh restarted the unsent-attempt clock')
        self.assertIsNone(restored.destination)
        self.assertIsNotNone(world.runner.positioning.steering_stopped_at)

    def test_later_subgap_confirmation_does_not_restart_original_source_deadline(self):
        world = self.delayed_retreat()
        world.warning = True
        world.mapped = True
        world.confirmation = 21.1
        world.advance(.1)
        world.step()
        self.assertEqual(world.runner.positioning.warning_at, 21.1)
        self.assertEqual(world.touches, [])
        world.warning = False
        restored = self.restore(world, 23.89)

        self.assertEqual(world.touches, [], 'A nearby flash restarted the original unsent-attempt deadline')
        self.assertIsNone(restored.destination)


if __name__ == '__main__':
    unittest.main()
