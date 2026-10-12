"""An accepted Go exposes the battlefield before warning workers start."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from legion.engine import Runner, RunError
from legion.vision import Hit
from test_joystick import scene
from test_recovery_transitions import ScenarioClock
from test_runner import config


class PanelWorld:
    def __init__(self, clock, ignore_first=False):
        self.clock = clock
        self.hidden = False
        self.ignore_first = ignore_first
        self.actions = []

    def screenshot(self):
        self.clock.wait(.05)
        image = scene()
        image.info['hidden'] = self.hidden
        return image

    def tap(self, x, y):
        self.actions.append((x, y))
        if (x, y) == (340., 750.):
            if self.ignore_first:
                self.ignore_first = False
            else:
                self.hidden = True


class CombatPanelStartupTests(unittest.TestCase):
    def setup_world(self, ignore_first=False):
        stack = ExitStack()
        self.addCleanup(stack.close)
        clock = ScenarioClock()
        world = PanelWorld(clock, ignore_first)
        runner = Runner(world, config(), clock)
        runner.avoidance_mode = 'Dodge'
        runner.avoidance.navigator = None
        runner.ensure_dungeon_screen = Mock()
        go = Hit(610, 500, 1, 30, 20)
        runner.seek = Mock(return_value=('go', go))
        runner.visible = Mock(return_value={4: go})
        runner.row_status = Mock(return_value=('go', go))

        def control(image, panel, kind):
            expected = 'expand' if image.info['hidden'] else 'collapse'
            return Hit(340, 750, 1, 30, 30) if kind == expected else None

        stack.enter_context(patch('legion.engine.panel_control', side_effect=control))
        stack.enter_context(patch('legion.engine.dungeon_visible', return_value=True))
        stack.enter_context(patch('legion.engine.time.monotonic', side_effect=lambda: clock.now))
        folder = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(patch('legion.engine.data_dir', return_value=Path(folder)))
        runner.wait_with_avoidance = Mock(side_effect=lambda index: self.assertTrue(world.hidden))
        runner.start_encounter(4)
        return runner, world

    def test_verified_collapse_precedes_monitoring_after_actual_go(self):
        runner, world = self.setup_world()
        runner.wait_for_boss(4, None)
        self.assertEqual(world.actions, [(610., 500.), (340., 750.)])
        runner.wait_with_avoidance.assert_called_once_with(4)

    def test_ignored_collapse_retries_panel_without_another_go(self):
        runner, world = self.setup_world(ignore_first=True)
        with self.assertRaises(RunError):
            runner.wait_for_boss(4, None)
        runner.wait_with_avoidance.assert_not_called()
        runner.wait_for_boss(4, None)
        self.assertEqual(world.actions, [(610., 500.), (340., 750.), (340., 750.)])
        runner.wait_with_avoidance.assert_called_once_with(4)


if __name__ == '__main__':
    unittest.main()
