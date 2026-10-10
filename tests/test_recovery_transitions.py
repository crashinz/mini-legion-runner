"""Action-sensitive controller handoffs, with recorded revival pixels.

The device changes state after an input, not after a fixed screenshot count.
Map perception is supplied separately; no Android input or wall-clock wait runs.
"""
import copy
import tempfile
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from legion.defeat import defeat_screen, safe_revive
from legion.engine import Runner, RunError
from legion.held_joystick import HeldJoystick
from legion.navigation import MapView
from legion.positions import PositionController
from legion.vision import Hit
from test_runner import FastControl, config, fixture


class ScenarioClock(FastControl):
    def __init__(self):
        super().__init__()
        self.now = 100.

    def active_time(self):
        return self.now

    def wait(self, seconds):
        self.check()
        self.waits.append(seconds)
        self.now += seconds
        self.check()


class RevivalDevice:
    def __init__(self, case, clock):
        self.case, self.clock = case, clock
        self.alive, self.dead = fixture('ragmar-revived'), fixture('defeat-ready')
        self.phase = 'approach'
        self.actions = []
        self.reads = 0

    def screenshot(self):
        self.reads += 1
        self.case.assertLess(self.reads, 100, 'Recovery did not make progress')
        self.clock.now += .2
        return (self.dead if self.phase == 'defeated' else self.alive).copy()

    def swipe(self, *gesture):
        self.actions.append(('move', self.phase))
        if self.phase == 'approach':
            self.phase = 'defeated'
        else:
            self.case.assertEqual(self.phase, 'revived')
            self.phase = 'settled'

    def tap(self, x, y):
        if self.phase == 'defeated':
            hit = safe_revive(self.dead)
            self.case.assertAlmostEqual(x, hit.x)
            self.case.assertAlmostEqual(y, hit.y)
            self.actions.append(('safe-revive',))
            self.phase = 'revived'
        else:
            self.case.assertIn(self.phase, ('settled', 'revived'))
            self.case.assertEqual((x, y), (610., 500.))
            self.actions.append(('go',))
            self.phase = 'combat'


class RecoveryTransitionTests(unittest.TestCase):
    def setUp(self):
        self.index = 2
        self.clock = ScenarioClock()
        self.device = RevivalDevice(self, self.clock)
        cfg = config()
        cfg.update(catalog_id='f1003', clear_mobs=True,
                   mob_stops={'f1003': {str(self.index): [6, 12]}})
        self.runner = Runner(self.device, cfg, self.clock)
        self.runner.panel_policy.hidden = True
        self.runner.positioning = PositionController(None, None)
        self.runner.positioning.phase = 'escape'
        self.runner.positioning_index = self.index
        self.runner.solo_loot_progress = {0: {'confirmed': True, 'skull_verified': True}}
        self.rewards = copy.deepcopy(self.runner.solo_loot_progress)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        folder = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.stack.enter_context(patch('legion.engine.data_dir', return_value=Path(folder)))
        self.stack.enter_context(patch('legion.engine.time.monotonic', side_effect=lambda: self.clock.now))

    def stage_perception(self):
        """Keep real stage/recovery/input logic; supply a known open map route."""
        view = MapView(np.float64([[1, 0, 0], [0, 1, 0]]),
                       np.full((1387, 780), 255, np.uint8), 30, 0,
                       np.asarray(self.device.alive))
        nav = Mock(grid=np.ones((70, 40), bool), cell_size=np.array([60, 60]))
        self.stack.enter_context(patch('legion.engine.navigator_for_config', return_value=nav))
        self.stack.enter_context(patch('legion.steering.TravelScenery.locate', return_value=view))
        self.stack.enter_context(patch('legion.leader.LeaderPosition.locate', side_effect=lambda *a:
            (390, 500) if self.device.phase == 'approach' else (390, 750)))
        self.stack.enter_context(patch('legion.preclear.near_staging', return_value=True))
        self.stack.enter_context(patch('legion.preclear.enemy_bars', return_value=0))
        self.stack.enter_context(patch('legion.preclear.mob_target_bar', return_value=False))
        self.stack.enter_context(patch('legion.engine.boss_bar', return_value=False))
        self.stack.enter_context(patch('legion.positions.waypoint', return_value=((390, 650), view.walkable)))
        self.stack.enter_context(patch('legion.engine.escape_gesture', return_value=(390, 965, 390, 1000, 300)))
        self.stack.enter_context(patch('legion.joystick.joystick_center', return_value=(390, 965)))

        def guard(image):
            self.assertFalse(defeat_screen(image), 'Defeat reached the generic covered-screen guard')
        self.runner.ensure_combat_screen = guard

    def encounter_perception(self):
        hit = Hit(610, 500, 1., 30, 20)
        self.runner.seek = Mock(return_value=('go', hit))
        self.runner.visible = Mock(return_value={self.index: hit})
        self.runner.row_status = Mock(return_value=('go', hit))
        self.runner.ensure_dungeon_screen = Mock()

    def test_preclear_death_revives_then_finishes_same_approach_before_go(self):
        self.stage_perception()
        position = self.runner.positioning
        result = self.runner.recover(lambda: self.runner.approach_with_revival(self.index))
        self.assertTrue(result)
        self.assertEqual(self.device.actions,
                         [('move', 'approach'), ('safe-revive',), ('move', 'revived')])
        self.assertFalse(self.runner.defeat_pending)
        self.assertFalse(self.runner.in_combat)
        self.assertIs(self.runner.positioning, position)
        self.assertEqual(self.runner.solo_loot_progress, self.rewards)

        self.encounter_perception()
        self.runner.start_encounter(self.index)
        self.runner.seek.assert_called_once_with(self.index)
        self.assertEqual(self.device.actions[-1], ('go',))
        self.assertIsNone(self.runner.positioning)
        self.assertEqual(self.runner.solo_loot_progress, self.rewards)

    def test_combat_revival_can_survive_another_death_during_optional_approach(self):
        self.stage_perception()
        self.encounter_perception()
        self.runner.defeat_pending = True
        self.runner.recover(lambda: self.runner.resume_after_defeat(self.index))
        self.assertEqual(self.device.actions,
                         [('move', 'approach'), ('safe-revive',), ('move', 'revived'), ('go',)])
        self.runner.seek.assert_called_once_with(self.index)
        self.assertFalse(self.runner.defeat_pending)
        self.assertEqual(self.runner.solo_loot_progress, self.rewards)

    def test_escape_defeat_releases_contact_then_revives_without_reward_or_boss_advance(self):
        self.runner.cfg['clear_mobs'] = False
        self.runner.avoidance_mode = 'Dodge'
        touches = []
        capture = SimpleNamespace(stopped=threading.Event(), joystick_touch=lambda *a: touches.append(a))
        hold = HeldJoystick(capture, self.clock, clock=lambda: self.clock.now, start_worker=False)
        self.addCleanup(hold.close)
        self.runner.held_joystick = hold
        self.assertTrue(hold.steer((390, 965), (450, 965), self.clock.now, 'escape'))
        self.device.phase = 'defeated'
        with self.assertRaisesRegex(RunError, 'Character defeated at boss 3'):
            self.runner.wait_with_avoidance(self.index)
        self.assertEqual([touch[0] for touch in touches], [0, 2, 1])
        self.assertFalse(hold.active)
        self.assertTrue(self.runner.defeat_pending)
        self.assertEqual(self.device.actions, [])
        self.encounter_perception()
        self.runner.recover(lambda: self.runner.resume_after_defeat(self.index))
        self.assertEqual(self.device.actions, [('safe-revive',), ('go',)])
        self.runner.seek.assert_called_once_with(self.index)
        self.assertFalse(self.runner.defeat_pending)
        self.assertEqual(self.runner.solo_loot_progress, self.rewards)


if __name__ == '__main__':
    unittest.main()
