"""Controller handoffs driven by accepted Go/joystick actions and fresh frames."""
import tempfile
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from legion.combat_panel import boss_bar
from legion.avoidance import DodgePlan
from legion.engine import ApproachCombat, Runner, RunError
from legion.held_joystick import HeldJoystick
from legion.navigation import MapView
from legion.preclear import mob_target_bar
from legion.positions import PositionController
from legion.vision import Hit
from test_joystick import scene
from test_recovery_transitions import ScenarioClock
from test_runner import config, fixture


class PullWorld:
    """Go walks toward the arena; a centered joystick stops at the pulled fight."""
    def __init__(self, case, clock, other=False, dies_during_approach=False):
        self.case, self.clock = case, clock
        self.other, self.dies_during_approach = other, dies_during_approach
        self.phase = 'approach'
        self.fight_at = self.quiet_at = None
        self.reads = self.go_count = self.skull_reads = 0
        self.actions = []
        self.quiet = scene()
        self.boss = self.quiet.copy()
        self.boss.paste(Image.open(Path(__file__).parent / 'fixtures/kaelthar-lava-hud.png'), (0, 90))

    def screenshot(self):
        self.clock.now += .1
        self.reads += 1
        self.case.assertLess(self.reads, 240, 'Combat handoff did not progress')
        if self.phase in ('combat', 'target-combat') and self.clock.now-self.fight_at >= 4:
            if self.other and self.phase == 'combat':
                self.phase = 'quiet'
                self.quiet_at = self.clock.now
            else:
                self.phase = 'done'
        if self.phase == 'combat' and self.dies_during_approach:
            # First frame ends preclear; the fresh handoff recheck sees the kill.
            self.dies_during_approach = False
            image = self.boss
            self.phase = 'done'
            return image.copy()
        return (self.boss if self.phase in ('combat', 'target-combat') else self.quiet).copy()

    def tap(self, x, y):
        self.case.assertEqual((x, y), (610., 500.))
        self.case.assertIn(self.phase, ('approach', 'quiet'), 'Another Go pulled an active fight back to the arena')
        if self.phase == 'quiet':
            self.case.assertGreaterEqual(self.clock.now-self.quiet_at, 15)
            self.phase = 'target-combat'
            self.fight_at = self.clock.now
        else:
            self.phase = 'travel'
        self.go_count += 1
        self.actions.append(('go', self.clock.now))

    def touch(self, action, x, y):
        self.actions.append(('touch', action, x, y))
        if action == 2:
            self.case.assertEqual((x, y), (390., 965.))
            self.case.assertEqual(self.phase, 'travel')
            self.phase = 'combat'
            self.fight_at = self.clock.now

    def swipe(self, *args):
        self.case.fail('The held joystick should handle travel interruption')


class PreclearCombatHandoffTests(unittest.TestCase):
    def setup_world(self, *, other=False, dies_during_approach=False, mode='Off'):
        stack = ExitStack()
        self.addCleanup(stack.close)
        clock = ScenarioClock()
        world = PullWorld(self, clock, other, dies_during_approach)
        self.assertTrue(boss_bar(world.boss))
        self.assertFalse(boss_bar(world.quiet))
        cfg = config()
        cfg.update(catalog_id='f1004', bosses=5, runs=1, clear_mobs=True, restart=[],
                   mob_stops={'f1004': {'4': [106, 58]}}, max_wait=90)
        runner = Runner(world, cfg, clock)
        runner.avoidance_mode = mode
        runner.skull_order = False
        runner.ensure_dungeon_screen = Mock()
        runner.ensure_combat_screen = Mock()
        runner.verify_reward_mode = Mock(return_value='f1004')
        runner.solo_rewards = Mock(return_value=True)
        hit = Hit(610, 500, 1., 30, 20)

        def row_status(image, index, row):
            killed = index < 4 or world.phase == 'done'
            if killed and index == 4:
                world.skull_reads += 1
            return ('skull' if killed else 'go'), hit

        def seek(index):
            # Perception supplies stable row identity; the production Go path
            # still rechecks the exact row immediately before its real tap.
            first = row_status(runner.screen(), index, hit)[0]
            second = row_status(runner.screen(), index, hit)[0]
            self.assertEqual(first, second)
            return second, hit

        runner.seek = Mock(side_effect=seek)
        runner.visible = Mock(return_value={4: hit})
        runner.row_status = Mock(side_effect=row_status)

        def panel(image=None, kind='expand', **kwargs):
            runner.set_panel_hidden(kind == 'collapse')
            return True

        runner.restore_boss_panel = Mock(side_effect=panel)
        runner.toggle_boss_panel = Mock(side_effect=panel)
        runner.observe_warning = Mock(return_value=SimpleNamespace(state='clear'))
        runner.wait_combat_frame = lambda: clock.wait(.3)
        capture = SimpleNamespace(stopped=threading.Event(), joystick_touch=world.touch)
        hold = HeldJoystick(capture, clock, clock=lambda: clock.now, start_worker=False)
        self.addCleanup(hold.close)
        runner.held_joystick = hold
        nav = Mock(grid=np.ones((80, 130), bool), cell_size=np.array([60, 60]))
        view = MapView(np.float64([[1, 0, 6000], [0, 1, 2800]]),
                       np.full((1387, 780), 255, np.uint8), 30, 0, np.asarray(world.quiet))
        nav.locate.return_value = view
        stack.enter_context(patch('legion.engine.navigator_for_config', return_value=nav))
        stack.enter_context(patch('legion.steering.TravelScenery.locate', return_value=view))
        # The accepted centered contact stops at the displayed (106,58).
        # Keep the mapped leader consistent with that arrival; the old fixed
        # (106,48) anchor incorrectly left it ten cells away during the fight.
        stack.enter_context(patch('legion.leader.LeaderPosition.locate', side_effect=lambda *args:
            (390, 100) if world.phase in ('approach', 'travel') else (390, 710)))
        stack.enter_context(patch('legion.leader.read_coordinates', return_value=(106, 58)))
        stack.enter_context(patch('legion.positions.grid_route', return_value=[[6390, 2900], [6390, 3510]]))
        stack.enter_context(patch('legion.joystick.joystick_center', return_value=(390, 965)))
        stack.enter_context(patch('legion.preclear.enemy_bars', return_value=0))
        stack.enter_context(patch('legion.preclear.mob_target_bar', return_value=False))
        stack.enter_context(patch('legion.engine.time.monotonic', side_effect=lambda: clock.now))
        folder = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(patch('legion.engine.data_dir', return_value=Path(folder)))

        def collect(index):
            self.assertEqual(index, 4)
            self.assertEqual(world.phase, 'done')
            self.assertGreaterEqual(world.skull_reads, 2)
            world.actions.append(('loot', index))

        runner.collect_solo_chest = Mock(side_effect=collect)
        return runner, world, clock, hold

    def test_pulled_boss_go_is_not_repeated_and_contact_is_released_before_loot(self):
        for mode in ('Off', 'Dodge'):
            with self.subTest(mode=mode):
                runner, world, clock, hold = self.setup_world(mode=mode)
                runner.run()
                self.assertEqual(world.go_count, 1)
                self.assertEqual([a[1] for a in world.actions if a[0] == 'touch'], [0, 2, 1])
                self.assertFalse(hold.active)
                self.assertIsNone(runner.go_capture)
                self.assertIsNone(runner.go_at)
                runner.collect_solo_chest.assert_called_once_with(4)
                self.assertEqual(world.actions[-1], ('loot', 4))

    def test_unidentified_other_boss_does_not_advance_target_and_retries_go_after_quiet(self):
        for mode in ('Off', 'Dodge'):
            with self.subTest(mode=mode):
                runner, world, clock, hold = self.setup_world(other=True, mode=mode)
                runner.run()
                self.assertEqual(world.go_count, 2)
                self.assertIsNone(runner.approach_combat_index)
                runner.collect_solo_chest.assert_called_once_with(4)
                self.assertFalse(hold.active)

    def test_boss_defeated_between_approach_and_fresh_handoff_still_collects_reward(self):
        runner, world, clock, hold = self.setup_world(dies_during_approach=True)
        runner.run()
        self.assertEqual(world.go_count, 1)
        runner.collect_solo_chest.assert_called_once_with(4)
        self.assertFalse(hold.active)

    def test_old_skull_skips_preclear_and_does_not_reclaim_old_reward(self):
        runner, world, clock, hold = self.setup_world()
        world.phase = 'done'
        runner.clear_approach = Mock(wraps=runner.clear_approach)
        runner.run()
        runner.clear_approach.assert_not_called()
        runner.collect_solo_chest.assert_not_called()
        self.assertEqual(world.go_count, 0)

    def test_quiet_gap_and_repeated_frame_restart_handoff_quiet_proof(self):
        runner, world, clock, hold = self.setup_world()
        runner.approach_combat_index = 4
        visible = runner.visible(world.quiet)
        runner.start_encounter = Mock()
        for second in range(100, 111):
            clock.now = runner.capture_started = second
            runner.retry_approach_combat(4, world.quiet, visible, True)
        self.assertEqual(runner.approach_quiet_since, 100)
        clock.now = runner.capture_started = 115
        runner.retry_approach_combat(4, world.quiet, visible, True)
        self.assertEqual(runner.approach_quiet_since, 115)
        runner.retry_approach_combat(4, world.quiet, visible, True)
        self.assertIsNone(runner.approach_quiet_since)
        runner.start_encounter.assert_not_called()

    def test_expired_offscreen_retreat_cannot_block_unfinished_target_retry_forever(self):
        from test_positions import scene as positioning_scene
        runner, world, clock, hold = self.setup_world(other=True, mode='Dodge')
        image, view, nav = positioning_scene()
        danger = np.zeros((1387, 780), np.uint8)
        danger[500:700, 400:600] = 255
        controller = PositionController(None, nav, {'fight': [500, 600], 'escape': [200, 500]})
        controller.update(image, DodgePlan('candidate', danger, (500, 600), (200, 500)),
                          view, clock.now, warning_seen=clock.now)
        clock.now += 8
        shifted = MapView(np.float64([[1, 0, 1000], [0, 1, 0]]), view.walkable, 30, 0, view.background)
        clear = DodgePlan('clear', np.zeros_like(danger), (200, 500))
        self.assertEqual(controller.update(image, clear, shifted, clock.now).state, 'clear')
        self.assertEqual(controller.phase, 'escape')
        runner.positioning = controller
        runner.approach_combat_index = 4
        runner.panel_policy.boss_seen = True
        world.phase = 'quiet'
        world.quiet_at = clock.now
        runner.observe_warning.side_effect = lambda current: controller.update(image, clear, shifted, clock.now)
        with self.assertRaisesRegex(RunError, 'approach combat ended'):
            runner.wait_with_avoidance(4)
        self.assertEqual(world.go_count, 1)
        self.assertGreaterEqual(clock.now-world.quiet_at, 15)
        self.assertLess(clock.now-world.quiet_at, 19)
        runner.collect_solo_chest.assert_not_called()

    def test_combat_or_warning_returning_during_final_go_validation_withholds_tap(self):
        for returning in ('boss', 'mob', 'enemy', 'warning'):
            with self.subTest(returning=returning):
                runner, world, clock, hold = self.setup_world(other=True)
                runner.approach_combat_index = 4
                world.phase = 'quiet'
                world.quiet_at = clock.now
                resumed = [False]
                seek = runner.seek

                def resume_during_seek(index):
                    found = seek(index)
                    resumed[0] = True
                    if returning == 'boss':
                        world.phase = 'combat'
                        world.fight_at = clock.now
                    elif returning == 'mob':
                        world.quiet = fixture('sareal-mobs-41')
                    return found

                runner.seek = Mock(side_effect=resume_during_seek)
                if returning == 'warning':
                    runner.warning_scanner = SimpleNamespace(last_confirmation=lambda: clock.now if resumed[0] else None)
                with patch('legion.preclear.mob_target_bar', wraps=mob_target_bar), \
                        patch('legion.preclear.enemy_bars', side_effect=lambda *a: int(returning == 'enemy' and resumed[0])):
                    visible = runner.visible(world.quiet)
                    for second in range(100, 115):
                        clock.now = runner.capture_started = second
                        runner.retry_approach_combat(4, world.quiet, visible, True)
                    clock.now = runner.capture_started = 115
                    with self.assertRaisesRegex(RunError, 'Combat or warning evidence returned'):
                        runner.retry_approach_combat(4, world.quiet, visible, True)
                self.assertEqual(world.go_count, 0)
                self.assertEqual(runner.approach_combat_index, 4)
                self.assertIsNone(runner.approach_quiet_since)
                runner.collect_solo_chest.assert_not_called()

    def test_warning_during_handoff_quiet_period_defers_the_verified_go_retry(self):
        runner, world, clock, hold = self.setup_world(other=True, mode='Dodge')
        runner.observe_warning.side_effect = lambda image: SimpleNamespace(
            state='checking' if world.quiet_at is not None and clock.now-world.quiet_at < 20 else 'clear')
        runner.run()
        self.assertEqual(world.go_count, 2)
        second_go = [action[1] for action in world.actions if action[0] == 'go'][1]
        self.assertGreaterEqual(second_go-world.quiet_at, 35)
        runner.collect_solo_chest.assert_called_once_with(4)

    def test_off_timer_mode_keeps_checking_unidentified_combat_for_quiet_retry(self):
        runner, world, clock, hold = self.setup_world(other=True)
        runner.cfg.update(mode='Per-boss timers', waits=[[30, 30] for _ in range(5)])
        runner.run()
        self.assertEqual(world.go_count, 2)
        second_go = [action[1] for action in world.actions if action[0] == 'go'][1]
        self.assertGreaterEqual(second_go-world.quiet_at, 15)
        self.assertLess(second_go-world.quiet_at, 20)
        runner.collect_solo_chest.assert_called_once_with(4)

    def test_fresh_handoff_rejects_wrong_index_old_frame_and_ordinary_mob(self):
        runner, world, clock, hold = self.setup_world()
        runner.start_encounter = Mock(return_value='verified-go')
        runner.screen = Mock(return_value=world.boss)
        runner.capture_started = clock.now
        self.assertEqual(runner.start_after_approach(4, ApproachCombat(3)), 'verified-go')
        runner.screen.assert_not_called()
        runner.capture_started = clock.now-1
        self.assertEqual(runner.start_after_approach(4, ApproachCombat(4)), 'verified-go')
        mob = fixture('sareal-mobs-41')
        self.assertTrue(mob_target_bar(mob))
        self.assertFalse(boss_bar(mob))
        runner.screen.return_value = mob
        runner.capture_started = clock.now
        self.assertEqual(runner.start_after_approach(4, ApproachCombat(4)), 'verified-go')
        self.assertIsNone(runner.approach_combat_index)
        self.assertEqual(runner.start_encounter.call_count, 3)

    def test_handoff_resets_old_route_and_revival_uses_it_without_extra_go(self):
        runner, world, clock, hold = self.setup_world()
        world.phase = 'combat'
        world.fight_at = clock.now
        old_route = runner.retreat_scenery
        runner.positioning = object()
        runner.positioning_index = 2
        runner.go_capture = ('old image', 1.)
        runner.go_at = 1.
        runner.revive_character = Mock()
        runner.clear_approach = Mock(return_value=ApproachCombat(4))
        runner.start_encounter = Mock()
        runner.defeat_pending = True
        runner.resume_after_defeat(4)
        runner.start_encounter.assert_not_called()
        runner.revive_character.assert_called_once()
        self.assertFalse(runner.defeat_pending)
        self.assertEqual(runner.approach_combat_index, 4)
        self.assertIsNone(runner.positioning)
        self.assertIsNone(runner.go_capture)
        self.assertIsNone(runner.go_at)
        self.assertIsNot(runner.retreat_scenery, old_route)

    def test_handoff_checks_defeat_and_layout_before_consuming_generic_hud(self):
        runner, world, clock, hold = self.setup_world()
        runner.screen = Mock(return_value=fixture('defeat-ready'))
        with self.assertRaisesRegex(RunError, 'Character defeated'):
            runner.start_after_approach(4, ApproachCombat(4))
        self.assertTrue(runner.defeat_pending)
        self.assertIsNone(runner.approach_combat_index)
        runner.screen.return_value = world.boss
        runner.ensure_combat_screen.side_effect = RunError('covered')
        with self.assertRaisesRegex(RunError, 'covered'):
            runner.start_after_approach(4, ApproachCombat(4))
        self.assertEqual(world.go_count, 0)


if __name__ == '__main__':
    unittest.main()
