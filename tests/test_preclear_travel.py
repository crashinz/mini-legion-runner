"""Go and held joystick must move the party before a saved stop can clear."""
from contextlib import ExitStack
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from legion.engine import Runner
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
        self.hold = None
        self.events = []
        self.image = scene()
        self.reads = 0
        self.stopped = threading.Event()
        self.joystick = True
        self.status = self.error = None
        self.old_wait = self.clock.wait
        self.clock.wait = self.wait

    def wait(self, seconds):
        # Actual contact watchdog bounds the integration, including releases.
        duration = seconds
        direction = None
        if self.hold and self.hold.active:
            duration = max(0., min(seconds, self.hold.deadline-self.clock.now))
            direction = np.subtract(self.hold.point, self.hold.origin)
        elif self.go:
            direction = self.target-self.point
        if direction is not None and np.linalg.norm(direction) > 0:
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
        self.wait(.05)
        return self.frame()

    def latest(self, after=0., **kwargs):
        self.wait(.05)
        return self.frame(), self.clock.now

    def start_capture(self, size):
        return self

    def close(self):
        pass

    def joystick_touch(self, action, x, y):
        if action == 2 and (x, y) == self.hold.origin and self.go:
            self.events.append(('handoff', self.point.copy(), self.clock.now))
            self.go = False
        self.events.append(('touch', action, x, y, self.clock.now))

    def start_go(self, index):
        self.events.append(('go', index, self.clock.now))
        self.go = True
        return object()

    def swipe(self, *args):
        self.case.fail('Travel must use the held contact')


class PreclearTravelTests(unittest.TestCase):
    def run_world(self, *, map_after_handoff=True):
        world = TravelWorld(self)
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
            if not map_after_handoff and any(event[0] == 'handoff' for event in world.events):
                return None
            x, y = image.info['point']-np.array([390, 650])
            return MapView(np.float64([[1, 0, x], [0, 1, y]]), ground, 30, 0, np.asarray(image))

        def hold(capture, control):
            world.hold = HeldJoystick(capture, control, clock=lambda: world.clock.now, start_worker=False)
            return world.hold

        with ExitStack() as stack:
            stack.enter_context(patch('legion.engine.time.monotonic', side_effect=lambda: world.clock.now))
            stack.enter_context(patch('legion.engine.navigator_for_config', return_value=nav))
            stack.enter_context(patch('legion.engine.boss_bar', return_value=False))
            stack.enter_context(patch('legion.held_joystick.HeldJoystick', side_effect=hold))
            stack.enter_context(patch('legion.steering.TravelScenery.locate', side_effect=view))
            stack.enter_context(patch('legion.leader.read_coordinates', side_effect=lambda image: image.info['cell']))
            stack.enter_context(patch('legion.joystick.joystick_center', return_value=(390, 965)))
            stack.enter_context(patch('legion.preclear.enemy_bars', return_value=0))
            stack.enter_context(patch('legion.preclear.mob_target_bar', return_value=False))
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
