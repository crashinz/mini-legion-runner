"""Persistent controller evidence in actual Runner warning records."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from test_avoidance_transitions import RetreatWorld


class WarningDiagnosticTests(unittest.TestCase):
    def test_failed_attempt_timestamp_survives_retry_and_explains_later_hold(self):
        world = RetreatWorld(self)
        world.motion_scale = 0.
        world.floor_visible = False
        records = []
        world.runner.diagnostics = SimpleNamespace(offer=lambda image, details: records.append(details))
        with patch('legion.engine.read_health', return_value=None):
            # A current warning keeps steering eligible even when the first
            # attempt fails. The real runner immediately begins another one.
            for _ in range(18):
                world.step()
                world.advance()
            failed = next(row for row in records if row['movement_unverified_since_monotonic'] is not None)
            self.assertTrue(failed['movement_pending'])
            self.assertIsNone(failed['movement_result'], 'Keep the existing per-attempt message-clearing semantics')
            self.assertEqual(failed['movement_unverified_since_monotonic'], 10.)
            self.assertEqual(failed['positioning_phase_at_monotonic'], 10.)
            self.assertGreater(failed['positioning_warning_at_monotonic'], 13.)
            self.assertIsNone(failed['positioning_steering_stopped_at_monotonic'])
            warning_at = world.runner.positioning.warning_at

            world.warning = False
            for _ in range(17):
                world.step()
                world.advance()

        stopped = next(row for row in records if row['positioning_steering_stopped_at_monotonic'] is not None)
        self.assertEqual(stopped['state'], 'holding')
        self.assertEqual(stopped['positioning_warning_at_monotonic'], warning_at)
        self.assertEqual(stopped['positioning_phase_at_monotonic'], 10.)
        self.assertGreaterEqual(stopped['positioning_steering_stopped_at_monotonic'] - warning_at, 2.5)
        self.assertIsNotNone(stopped['movement_unverified_since_monotonic'])
        self.assertFalse(stopped['whole_party_clear'])

    def test_absent_positioning_and_unfailed_movement_are_recorded_as_null(self):
        world = RetreatWorld(self)
        image = world.frame()
        plan = world.observe()
        records = []
        world.runner.positioning = None
        world.runner.diagnostics = SimpleNamespace(offer=lambda image, details: records.append(details))
        with patch('legion.engine.read_health', return_value=None):
            world.runner.record_warning(image, plan, 0., 0)
        for name in ('movement_unverified_since_monotonic', 'positioning_warning_at_monotonic',
                     'positioning_phase_at_monotonic', 'positioning_steering_stopped_at_monotonic'):
            self.assertIn(name, records[0])
            self.assertIsNone(records[0][name])


if __name__ == '__main__':
    unittest.main()
