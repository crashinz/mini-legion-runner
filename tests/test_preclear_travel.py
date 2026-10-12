"""Go and held joystick must move the party before a saved stop can clear."""
from contextlib import ExitStack
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import ImageDraw

from legion.engine import Runner, ApproachCombat
from legion.held_joystick import HeldJoystick
from legion.navigation import MapView
from legion.preclear import GoApproach
from test_joystick import scene
from test_recovery_transitions import ScenarioClock
from test_runner import config


class TravelWorld:
    def __init__(self, case):
        self.case = case
        self.clock = ScenarioClock()
        self.point = np.array([23., 64.]) * 60 + 30
        self.target = np.array([61., 51.]) * 60 + 30
        self.go = False
        self.manual_go = False
        self.hold = None
        self.events = []
        self.image = scene()
        self.reads = 0
        self.stopped = threading.Event()
        self.joystick = True
        self.boss_at = self.warning_at = None
        self.stall_after_boss = False
        self.deadlines = []
        self.arrival_at = None
        self.settled_drift_after = None
        self.drifted_at = None
        self.status = self.error = None
        self.old_wait = self.clock.wait
        self.clock.wait = self.wait

    def wait(self, seconds):
        if (self.settled_drift_after is not None and self.arrival_at is not None and self.drifted_at is None
                and self.clock.now-self.arrival_at>=self.settled_drift_after):
            self.point += np.array([360., 0.])
            self.drifted_at = self.clock.now
        # Actual contact watchdog bounds the integration, including releases.
        duration = seconds
        direction = None
        if self.hold and self.hold.active:
            if self.boss_at is not None:self.deadlines.append(self.hold.deadline)
            duration = max(0., min(seconds, self.hold.deadline-self.clock.now))
            direction = np.subtract(self.hold.point, self.hold.origin)
        elif self.go:
            direction = self.target-self.point
        if direction is not None and np.linalg.norm(direction) > 0 and not (self.stall_after_boss and self.boss_at is not None):
            self.point += direction/np.linalg.norm(direction) * min(300*duration, np.linalg.norm(self.target-self.point))
        self.old_wait(seconds)
        if self.hold:
            self.hold.tick()

    def frame(self):
        self.reads += 1
        self.case.assertLess(self.reads, 1000, 'Preclear did not reach/clear the saved stop')
        image = self.image.copy()
        image.info['point'] = self.point.copy()
        image.info['cell'] = tuple(np.floor(self.point/60).astype(int))
        return image

    def screenshot(self):
        self.wait(.25 if self.manual_go and self.go else .05)
        return self.frame()

    def latest(self, after=0., **kwargs):
        self.wait(.25 if self.manual_go and self.go else .05)
        return self.frame(), self.clock.now

    def start_capture(self, size):
        return self

    def close(self):
        pass

    def joystick_touch(self, action, x, y):
        if action == 2 and (x, y) == self.hold.origin and self.go:
            self.events.append(('handoff', self.point.copy(), self.clock.now))
            self.go = False
        if action == 2 and (x, y) == self.hold.origin and np.linalg.norm(self.point-self.target)<=120:
            if self.arrival_at is None:self.arrival_at = self.clock.now
        self.events.append(('touch', action, x, y, self.clock.now))

    def start_go(self, index):
        # The production Go tap releases any centered acquisition contact.
        if self.hold:self.hold.release()
        self.events.append(('go', index, self.clock.now))
        self.go = True
        return object()

    def swipe(self, *args):
        self.case.fail('Travel must use the held contact')


class PreclearTravelTests(unittest.TestCase):
    def run_world(self, *, map_after_handoff=True, boss_during_travel=False, manual_go=False,
                  unreadable_initial=False, always_unreadable=False, start_at_stop=False,
                  map_available=True, joystick_available=True, boss_near_stop=False,
                  warning_during_boss=False, stall_after_boss=False, lose_map_during_boss=False,
                  slow_final_plan=False, settled_drift_after=None):
        world = TravelWorld(self)
        world.go = world.manual_go = manual_go
        world.stall_after_boss = stall_after_boss
        world.settled_drift_after = settled_drift_after
        if start_at_stop:world.point = world.target.copy()
        cfg = config()
        cfg.update(catalog_id='f1004', mob_stops={'f1004': {'0': [61, 51]}})
        logs = []
        runner = Runner(world, cfg, world.clock,
                        lambda kind, text: logs.append((text, world.point.copy())) if kind == 'log' else None)
        runner.panel_policy.hidden = True
        runner.ensure_combat_screen = Mock()
        runner.restore_boss_panel = Mock()
        runner.start_encounter = world.start_go
        ground = np.full((1387, 780), 255, np.uint8)
        nav = SimpleNamespace(grid=np.ones((90, 130), bool), cell_size=np.array([60, 60]))

        def view(image, *_):
            if not map_available:return None
            if lose_map_during_boss and world.boss_at is not None:return None
            if not map_after_handoff and any(event[0] == 'handoff' for event in world.events):
                return None
            x, y = image.info['point']-np.array([390, 650])
            return MapView(np.float64([[1, 0, x], [0, 1, y]]), ground, 30, 0, np.asarray(image))

        def hold(capture, control):
            world.hold = HeldJoystick(capture, control, clock=lambda: world.clock.now, start_worker=False)
            if settled_drift_after is not None:
                original = world.hold.steer
                def delayed_gather(start, end, captured, *args, **kwargs):
                    # A delayed final gathering input is genuinely rejected by
                    # the unchanged held-input source-age guard. The subsequent
                    # settled lull must not consume a future movement budget.
                    if start == end and world.arrival_at is not None and 1<=world.clock.now-world.arrival_at<2:
                        world.wait(.45)
                    return original(start, end, captured, *args, **kwargs)
                world.hold.steer = delayed_gather
            return world.hold

        def combat(image):
            active=(boss_during_travel and any(event[0] == 'go' for event in world.events) or
                    boss_near_stop and not world.go and np.linalg.norm(world.point-world.target)<=250 and
                    any(event[:2] == ('touch', 2) and event[2:4] != (390, 965) for event in world.events))
            if active and world.boss_at is None:world.boss_at = world.clock.now
            if world.boss_at is not None and warning_during_boss:
                ImageDraw.Draw(image).ellipse((290, 680, 530, 910), fill=(200, 70, 120))
                if world.warning_at is None:world.warning_at = world.clock.now
            return world.boss_at is not None

        from legion.positions import waypoint as real_waypoint
        def waypoint(*args, **kwargs):
            result = real_waypoint(*args, **kwargs)
            if slow_final_plan and world.boss_at is not None and world.clock.now-world.boss_at>=2.8:
                world.clock.now += .3
            return result

        with ExitStack() as stack:
            stack.enter_context(patch('legion.engine.time.monotonic', side_effect=lambda: world.clock.now))
            stack.enter_context(patch('legion.engine.navigator_for_config', return_value=nav))
            stack.enter_context(patch('legion.engine.boss_bar', side_effect=combat))
            stack.enter_context(patch('legion.held_joystick.HeldJoystick', side_effect=hold))
            stack.enter_context(patch('legion.steering.TravelScenery.locate', side_effect=view))
            stack.enter_context(patch('legion.positions.waypoint', side_effect=waypoint))
            stack.enter_context(patch('legion.leader.read_coordinates', side_effect=lambda image:
                None if always_unreadable or unreadable_initial and not any(event[0] == 'go' for event in world.events)
                else image.info['cell']))
            stack.enter_context(patch('legion.joystick.joystick_center', return_value=(390, 965) if joystick_available else None))
            stack.enter_context(patch('legion.preclear.enemy_bars', return_value=0))
            stack.enter_context(patch('legion.preclear.mob_target_bar', return_value=False))
            if settled_drift_after is not None:
                stack.enter_context(patch('legion.preclear.clearance_timing', return_value=(25, 10)))
            cleared = runner.clear_approach(0)
        return cleared, world, logs

    def test_quantized_go_motion_hands_off_near_stop_then_holds_to_actual_arrival(self):
        cleared, world, logs = self.run_world()
        self.assertTrue(cleared)
        handoffs = [event for event in world.events if event[0] == 'handoff']
        self.assertEqual(len(handoffs), 1)
        # At 300 world pixels/s, .8s lookahead plus the existing 300px
        # handoff margin cannot justify stopping 900px before the saved point.
        self.assertLess(np.linalg.norm(handoffs[0][1]-world.target), 600)
        self.assertEqual(sum(event[0] == 'go' for event in world.events), 1)
        arrived = [(text, point) for text, point in logs if 'reached the mob stop' in text]
        self.assertEqual(len(arrived), 1)
        self.assertLessEqual(np.linalg.norm(arrived[0][1]-world.target), 120)
        self.assertFalse(any('Mob clearance unverified' in text for text, _ in logs))
        directional = [event for event in world.events if event[:2] == ('touch', 2) and event[2:4] != (390, 965)]
        self.assertGreater(len(directional), 5)
        first, last = directional[0][-1], directional[-1][-1]
        self.assertGreater(last-first, .5)
        self.assertFalse(any(event[:2] == ('touch', 1) and first < event[-1] < last for event in world.events))
        self.assertFalse(world.hold.active)

    def test_lost_map_after_go_handoff_releases_without_driving_or_claiming_arrival(self):
        cleared, world, logs = self.run_world(map_after_handoff=False)
        self.assertFalse(cleared)
        self.assertFalse(any('reached the mob stop' in text for text, _ in logs))
        self.assertTrue(any('Mob clearance unverified' in text for text, _ in logs))
        self.assertFalse(any(event[:2] == ('touch', 2) and event[2:4] != (390, 965)
                             for event in world.events))
        self.assertFalse(world.hold.active)

    def test_boss_aggro_during_near_verified_approach_finishes_stop_within_three_seconds(self):
        result, world, logs = self.run_world(boss_near_stop=True)
        self.assertIsInstance(result, ApproachCombat)
        self.assertEqual(result.index, 0)
        self.assertEqual(sum(event[0] == 'go' for event in world.events), 1)
        self.assertTrue(any('reached the mob stop' in text for text, _ in logs))
        self.assertLessEqual(np.linalg.norm(world.point-world.target), 120)
        self.assertLessEqual(world.clock.now-world.boss_at, 3.1)
        self.assertTrue(world.deadlines)
        self.assertLessEqual(max(world.deadlines), world.boss_at+3)
        self.assertFalse(world.hold.active)

    def test_final_planning_cannot_start_input_after_combat_approach_deadline(self):
        result, world, logs = self.run_world(boss_near_stop=True, stall_after_boss=True, slow_final_plan=True)
        self.assertIsInstance(result, ApproachCombat)
        self.assertGreater(world.clock.now-world.boss_at, 3)
        self.assertFalse(any(event[:2] == ('touch', 2) and event[2:4] != (390, 965)
                             and event[-1]>=world.boss_at+3 for event in world.events))
        self.assertLessEqual(max(world.deadlines), world.boss_at+3)
        self.assertFalse(world.hold.active)

    def test_boss_aggro_far_from_stop_cancels_go_and_hands_off_immediately(self):
        result, world, logs = self.run_world(boss_during_travel=True)
        self.assertIsInstance(result, ApproachCombat)
        self.assertGreater(np.linalg.norm(world.point-world.target), 300)
        self.assertFalse(world.go)
        self.assertLess(world.clock.now-world.boss_at, .4)
        self.assertFalse(any('reached the mob stop' in text for text, _ in logs))
        self.assertFalse(any(event[:2] == ('touch', 2) and event[2:4] != (390, 965) for event in world.events))

    def test_visible_warning_interrupts_near_approach_before_more_directional_input(self):
        result, world, logs = self.run_world(boss_near_stop=True, warning_during_boss=True)
        self.assertIsInstance(result, ApproachCombat)
        self.assertIsNotNone(world.warning_at)
        self.assertGreater(np.linalg.norm(world.point-world.target), 120)
        self.assertFalse(any(event[:2] == ('touch', 2) and event[2:4] != (390, 965)
                             and event[-1]>=world.warning_at for event in world.events))
        self.assertFalse(world.hold.active)

    def test_near_boss_approach_stall_cannot_delay_combat_monitoring_over_three_seconds(self):
        result, world, logs = self.run_world(boss_near_stop=True, stall_after_boss=True)
        self.assertIsInstance(result, ApproachCombat)
        self.assertGreater(np.linalg.norm(world.point-world.target), 120)
        self.assertLessEqual(world.clock.now-world.boss_at, 3.1)
        self.assertFalse(world.hold.active)

    def test_lost_current_map_during_near_boss_approach_hands_off_without_more_input(self):
        result, world, logs = self.run_world(boss_near_stop=True, lose_map_during_boss=True)
        self.assertIsInstance(result, ApproachCombat)
        self.assertLess(world.clock.now-world.boss_at, .4)
        self.assertFalse(any(event[:2] == ('touch', 2) and event[2:4] != (390, 965)
                             and event[-1]>=world.boss_at for event in world.events))
        self.assertFalse(world.hold.active)

    def test_manual_go_is_stopped_once_to_establish_position_then_reaches_stop(self):
        result, world, logs = self.run_world(manual_go=True)
        self.assertTrue(result)
        initial_stop = next(i for i, event in enumerate(world.events) if event[0] == 'handoff')
        runner_go = next(i for i, event in enumerate(world.events) if event[0] == 'go')
        self.assertLess(initial_stop, runner_go)
        self.assertEqual(sum('stopped existing navigation' in text for text, _ in logs), 1)
        self.assertLessEqual(np.linalg.norm(world.point-world.target), 120)
        self.assertTrue(any('reached the mob stop' in text for text, _ in logs))
        self.assertFalse(world.hold.active)

    def test_boss_aggro_with_lost_map_hands_off_without_unverified_direction(self):
        result, world, logs = self.run_world(boss_during_travel=True, map_after_handoff=False)
        self.assertIsInstance(result, ApproachCombat)
        self.assertFalse(any('reached the mob stop' in text for text, _ in logs))
        self.assertFalse(any(event[:2] == ('touch', 2) and event[2:4] != (390, 965)
                             for event in world.events))
        self.assertFalse(world.hold.active)

    def test_unreadable_start_uses_one_verified_go_then_actual_stop_and_route(self):
        result, world, logs = self.run_world(unreadable_initial=True)
        self.assertTrue(result)
        self.assertEqual(sum(event[0] == 'go' for event in world.events), 1)
        self.assertTrue(any('reached the mob stop' in text for text, _ in logs))
        self.assertLessEqual(np.linalg.norm(world.point-world.target), 120)
        self.assertGreater(sum(event[:2] == ('touch', 2) and event[2:4] != (390, 965)
                               for event in world.events), 1)

    def test_go_with_no_readable_coordinates_is_cancelled_without_repeated_go(self):
        result, world, logs = self.run_world(always_unreadable=True)
        self.assertFalse(result)
        self.assertEqual(sum(event[0] == 'go' for event in world.events), 1)
        self.assertFalse(world.go)
        self.assertFalse(world.hold.active)
        self.assertFalse(any('reached the mob stop' in text for text, _ in logs))
        self.assertFalse(any(event[:2] == ('touch', 2) and event[2:4] != (390, 965)
                             for event in world.events))

    def test_readable_near_stop_does_not_send_go_when_map_is_missing(self):
        result, world, logs = self.run_world(start_at_stop=True, map_available=False)
        self.assertFalse(result)
        self.assertFalse(any(event[0] == 'go' for event in world.events))
        self.assertFalse(any('reached the mob stop' in text for text, _ in logs))

    def test_unavailable_acquisition_joystick_cannot_wait_indefinitely(self):
        result, world, logs = self.run_world(manual_go=True, joystick_available=False)
        self.assertFalse(result)
        self.assertTrue(any('no fresh joystick stop' in text for text, _ in logs))
        self.assertFalse(any(event[0] == 'go' for event in world.events))

    def test_settled_combat_wait_does_not_consume_later_position_recovery_budget(self):
        result, world, logs = self.run_world(settled_drift_after=20)
        self.assertTrue(result)
        self.assertIsNotNone(world.drifted_at)
        self.assertTrue(world.hold.rejections)
        self.assertGreaterEqual(world.clock.now-world.arrival_at, 25)
        self.assertTrue(any(event[:2] == ('touch', 2) and event[2:4] != (390, 965)
                            and event[-1]>world.drifted_at for event in world.events))
        self.assertFalse(any('no fresh verified joystick input' in text for text, _ in logs))
        self.assertEqual(sum(event[0] == 'go' for event in world.events), 1)
        self.assertFalse(world.hold.active)


class GoApproachTests(unittest.TestCase):
    target = np.array([61, 51])*60+30

    @staticmethod
    def point(x, y=51):
        return np.array([x, y])*60+30

    def test_one_cell_tick_does_not_forecast_sixteen_cells_of_travel(self):
        approach = GoApproach()
        self.assertFalse(approach.near(self.point(45), 10, self.target))
        self.assertFalse(approach.near(self.point(46), 10.05, self.target))
        # Repeated pixels cannot shorten the velocity measurement baseline.
        for at in (10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.7):
            self.assertFalse(approach.near(self.point(46), at, self.target))
        self.assertEqual(approach.previous[0], 10)

    def test_sustained_go_motion_retains_existing_predictive_handoff(self):
        approach = GoApproach()
        self.assertFalse(approach.near(self.point(52), 10, self.target))
        self.assertFalse(approach.near(self.point(55), 10.2, self.target))
        self.assertTrue(approach.near(self.point(55), 10.8, self.target))

    def test_stale_gap_restarts_measurement_and_older_sources_do_not_rewind_it(self):
        approach = GoApproach()
        self.assertFalse(approach.near(self.point(50), 10, self.target))
        self.assertFalse(approach.near(self.point(54), 12, self.target))
        self.assertFalse(approach.near(self.point(45), 10.5, self.target))
        self.assertEqual(approach.previous[0], 12)
        self.assertFalse(approach.near(self.point(55), 12.05, self.target))
        self.assertEqual(approach.previous[0], 12)

    def test_actual_near_stop_and_caluso_handoff_need_no_velocity_prediction(self):
        self.assertTrue(GoApproach().near(self.point(57), 10, self.target))
        self.assertTrue(GoApproach().near(self.point(105, 54), 10, self.point(106, 58)))


if __name__ == '__main__':
    unittest.main()
