"""Gesture duration must bound real contact, including a stalled controller."""
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from legion.engine import Runner
from legion.held_joystick import HeldJoystick
from legion.joystick import escape_gesture
from test_joystick import scene, plan
from test_runner import config, Device, FastControl


class HeldRouteDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        self.position = np.array([390., 735.])
        self.direction = np.zeros(2)
        self.origin = None
        self.events = []
        self.control = FastControl()
        self.capture = SimpleNamespace(stopped=threading.Event(), joystick_touch=self.touch)
        self.hold = HeldJoystick(self.capture, self.control, clock=lambda: self.now, start_worker=False)
        self.addCleanup(self.hold.close)

    def touch(self, action, x, y):
        self.events.append((self.now, action, x, y))
        if action == 0:
            self.origin = np.array([x, y])
        elif action == 1:
            self.origin = None
            self.direction[:] = 0
        else:
            delta = np.array([x, y]) - self.origin
            distance = np.linalg.norm(delta)
            self.direction = delta / distance if distance else np.zeros(2)

    def advance(self, seconds):
        end = self.now + seconds
        if self.hold.active:
            until = min(end, self.hold.deadline)
            # Known simulated motion responds only to actual DOWN/MOVE/UP.
            # This is a route-budget test, not a calibrated game-speed claim.
            self.position += self.direction * 480 * max(0., until - self.now)
            self.now = until
            self.hold.tick()
        self.now = end
        self.hold.tick()

    def runner(self, route):
        cfg = config()
        cfg.update(avoidance_mode='Dodge', avoidance_input='Joystick drag')
        runner = Runner(Device([]), cfg, self.control)
        runner.held_joystick = self.hold
        runner.native_size = (780, 1387)
        runner.avoidance.update = Mock(return_value=route)
        runner.record_warning = Mock()
        runner.show_plan = Mock()
        return runner

    def dispatch(self, runner, image):
        runner.capture_started = self.now
        runner.combat_checked_image = image
        with patch('legion.engine.time.monotonic', return_value=self.now):
            runner.observe_warning(image)

    def test_runner_short_escape_stops_before_endpoint_and_unverified_ground(self):
        image = scene()
        route = plan((390, 635))
        route.screen_to_map = np.float64([[1, 0, 0], [0, 1, 0]])
        route.mapped_ground[:610, :] = 0  # Ground beyond the verified waypoint.
        duration = escape_gesture(image, route)[-1] / 1000
        self.assertLess(duration, .15)
        runner = self.runner(route)
        self.dispatch(runner, image)
        self.assertEqual([event[1] for event in self.events], [0, 2])

        self.advance(.4)  # No next observation arrives to stop the contact.

        self.assertFalse(self.hold.active, 'Held input ignored the short gesture duration')
        self.assertEqual([event[1] for event in self.events], [0, 2, 1])
        self.assertAlmostEqual(self.events[-1][0], 10. + duration)
        self.assertGreater(self.position[1], 635, 'Contact continued beyond the verified waypoint')
        self.assertEqual(runner.adb.swipes, [])

    def test_same_or_older_source_cannot_extend_short_contact_budget(self):
        self.assertTrue(self.hold.steer((390, 965), (390, 895), 10., 'escape', max_hold_seconds=.1))
        self.advance(.04)
        self.assertTrue(self.hold.steer((390, 965), (390, 895), 10., 'escape', max_hold_seconds=.1))
        self.advance(.04)
        self.assertTrue(self.hold.steer((390, 965), (390, 895), 9.99, 'escape', max_hold_seconds=.3))
        self.advance(.04)

        self.assertFalse(self.hold.active)
        self.assertAlmostEqual(self.events[-1][0], 10.1)
        self.assertEqual([event[1] for event in self.events], [0, 2, 2, 2, 1])

    def test_fresh_revalidated_routes_renew_without_extra_down(self):
        image = scene()
        route = plan((390, 400))
        route.screen_to_map = np.float64([[1, 0, 0], [0, 1, 0]])
        runner = self.runner(route)
        self.dispatch(runner, image)
        for _ in range(3):
            self.advance(.1)
            self.assertTrue(self.hold.active)
            route.anchor = tuple(np.rint(self.position).astype(int))
            self.dispatch(runner, image.copy())

        self.assertEqual([event[1] for event in self.events], [0, 2, 2, 2, 2])
        self.assertTrue(self.hold.active)
        self.assertGreater(self.hold.deadline, 10.6)
        self.control.stop.set()
        self.hold.tick()
        self.assertFalse(self.hold.active)
        self.assertEqual(self.events[-1][1], 1)

    def test_new_short_route_shortens_existing_contact(self):
        self.assertTrue(self.hold.steer((390, 965), (390, 895), 10., 'preclear', max_hold_seconds=.6))
        self.advance(.1)
        self.assertTrue(self.hold.steer((390, 965), (390, 895), self.now, 'preclear', max_hold_seconds=.1))
        self.advance(.2)
        self.assertFalse(self.hold.active)
        self.assertAlmostEqual(self.events[-1][0], 10.2)
        self.assertEqual(sum(event[1] == 0 for event in self.events), 1)

    def test_route_limit_never_relaxes_existing_hold_or_pixel_deadlines(self):
        for age, duration, expected in ((0., 2., .65), (.39, 2., .46), (.39, .1, .1)):
            with self.subTest(age=age, duration=duration):
                self.hold.release()
                self.assertTrue(self.hold.steer((390, 965), (390, 895), self.now - age,
                    'escape', max_hold_seconds=duration))
                self.assertAlmostEqual(self.hold.deadline - self.now, expected)
        self.hold.release()
        self.assertFalse(self.hold.steer((390, 965), (390, 895), self.now - .401,
            'escape', max_hold_seconds=.1))
        self.assertFalse(self.hold.active)

    def test_centred_wait_keeps_legacy_default_and_expired_origin_cannot_restart(self):
        self.assertTrue(self.hold.steer((390, 965), (390, 895), self.now, 'escape', max_hold_seconds=.1))
        self.advance(.05)
        origin = self.hold.origin
        self.assertTrue(self.hold.steer(origin, origin, self.now, 'wait', expected_origin=origin))
        self.assertAlmostEqual(self.hold.deadline - self.now, .65)
        np.testing.assert_array_equal(self.direction, [0., 0.])
        self.advance(.66)
        self.assertFalse(self.hold.steer(origin, (390, 895), self.now, 'escape',
            expected_origin=origin, max_hold_seconds=.1))
        self.assertEqual(sum(event[1] == 0 for event in self.events), 1)


if __name__ == '__main__':
    unittest.main()
