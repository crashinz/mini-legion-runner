"""Action-sensitive retreat simulation across the production controllers.

Perception supplies a known open map and observed party positions. Real runner
dispatch, positioning, joystick geometry, retry limits, and held-contact safety
drive the world; this is not recorded open-loop movement or a live-game claim.
"""
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from legion.avoidance import DodgeController, DodgePlan
from legion.engine import Runner, Stopped
from legion.held_joystick import HeldJoystick
from legion.navigation import MapView
from legion.positions import PositionController
from test_runner import config


class RetreatWorld:
    """Movement changes map positions and camera only while a contact steers."""
    hazard_bounds = (330., 1650., 450., 1810.)

    def __init__(self, case):
        self.case = case
        self.now = 10.
        self.warning = True
        self.leader = np.array([390., 1735.])
        self.followers = [np.array([400., 1775.]), np.array([380., 1785.])]
        self.camera = np.array([0., 1000.])
        self.direction = np.zeros(2)
        self.origin = None
        self.touches, self.trace, self.logs = [], [], []
        self.control = SimpleNamespace(stop=threading.Event(), paused=threading.Event(),
            preview=threading.Event(), session=None, check=self.check,
            active_time=lambda: self.now)
        capture = SimpleNamespace(stopped=threading.Event(), joystick_touch=self.touch)
        self.hold = HeldJoystick(capture, self.control, clock=lambda: self.now, start_worker=False)
        case.addCleanup(self.hold.close)
        cfg = config()
        cfg.update(avoidance_mode='Off', avoidance_input='Joystick drag')
        device = SimpleNamespace(tap=self.unexpected_input, swipe=self.unexpected_input)
        self.runner = Runner(device, cfg, self.control,
                             lambda kind, value: self.logs.append(value) if kind == 'log' else None)
        self.runner.avoidance_mode = 'Dodge'
        self.runner.native_size = (780, 1387)
        self.runner.held_joystick = self.hold
        self.runner.positioning_engaged = True
        self.runner.dodging = DodgeController(None)
        nav = SimpleNamespace(grid=np.ones((160, 40), bool), cell_size=np.array([20, 20]))
        self.old_goal = np.array([390., 1000.])
        self.runner.positioning = PositionController(None, nav,
            {'fight': self.leader.tolist(), 'escape': self.old_goal.tolist(), 'source': 'Go-route'},
            party_radius=50, gather_enabled=True)
        self.observer = SimpleNamespace(update=self.observe, current_view=None,
            diagnostic={}, leader_verified=True, raw_warning=None, panel=None)
        self.runner.avoidance = self.observer
        # The simulation guarantees its screen identity. Warning/party evidence
        # is supplied below; all downstream motion controllers remain real.
        self.runner.ensure_combat_screen = lambda image: setattr(self.runner, 'combat_checked_image', image)
        with Image.open(Path(__file__).parent / 'fixtures' / 'joystick-live.png') as image:
            self.joystick = image.convert('RGB')
        self.walkable = np.full((1387, 780), 255, np.uint8)

    def check(self):
        if self.control.stop.is_set():
            raise Stopped()

    def unexpected_input(self, *args):
        self.case.fail('Retreat used a ground tap or an unheld swipe')

    def touch(self, action, x, y):
        self.touches.append((self.now, action, x, y))
        if action == 0:
            self.origin = np.array([x, y])
        elif action == 1:
            self.origin = None
            self.direction[:] = 0
        else:
            vector = np.array([x, y]) - self.origin
            distance = np.linalg.norm(vector)
            self.direction = vector / distance if distance else np.zeros(2)

    def advance(self, seconds=.2):
        # Honor the independent contact deadline even if the next frame stalls.
        moving = min(seconds, max(0., self.hold.deadline - self.now)) if self.hold.active else 0.
        self.leader += self.direction * 100. * moving
        for follower, speed in zip(self.followers, (90., 85.)):
            follower += self.direction * speed * moving
        self.camera = np.array([0., 1000.]) + .4 * (self.leader - np.array([390., 1735.]))
        self.now += seconds
        self.hold.tick()

    def clearance(self, point):
        left, top, right, bottom = self.hazard_bounds
        delta = np.maximum(np.maximum(np.array([left, top]) - point,
                                      point - np.array([right, bottom])), 0.)
        return float(np.linalg.norm(delta))

    def formation_clear(self):
        # Independently measure the simulated bodies against the world hazard;
        # do not use a controller's arrival flag as the test's safety oracle.
        return self.clearance(self.leader) >= 95 and all(self.clearance(p) >= 135 for p in self.followers)

    def frame(self):
        image = Image.new('RGB', (780, 1387), (170, 160, 140))
        image.paste(self.joystick, (300, 875))
        background = np.asarray(image).copy()
        self.mask = np.zeros((1387, 780), np.uint8)
        left, top, right, bottom = np.rint(np.array(self.hazard_bounds) - np.tile(self.camera, 2)).astype(int)
        if self.warning:
            self.mask[max(0, top):min(1387, bottom), max(0, left):min(780, right)] = 255
            draw = ImageDraw.Draw(image)
            draw.rectangle((left, top, right - 1, bottom - 1), fill=(215, 70, 105))
        self.anchor = tuple(np.rint(self.leader - self.camera).astype(int))
        self.party = tuple(tuple(np.rint(p - self.camera).astype(int)) for p in self.followers)
        draw = ImageDraw.Draw(image)
        for x, y in (self.anchor, *self.party):
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(30, 210, 240))
        matrix = np.float64([[1, 0, self.camera[0]], [0, 1, self.camera[1]]])
        self.observer.current_view = MapView(matrix, self.walkable, 30, 0., background)
        self.observer.raw_warning = self.mask
        return image

    def observe(self, *args):
        x, y = self.anchor
        threatened = bool(self.mask[y, x])
        danger = self.mask if threatened else np.zeros_like(self.mask)
        return DodgePlan('candidate' if threatened else 'clear', danger, self.anchor,
            (x, y - 300) if threatened else None, party=self.party,
            mapped_ground=self.walkable, screen_to_map=self.observer.current_view.screen_to_map,
            leader_verified=True)

    def step(self, age=0.):
        image = self.frame()
        self.runner.capture_started = self.now - age
        self.runner.last_image = image
        with patch('legion.engine.time.monotonic', return_value=self.now):
            plan = self.runner.observe_warning(image)
        self.trace.append(dict(at=self.now, state=plan.state, purpose=plan.purpose,
            phase=self.runner.positioning.phase, leader=self.leader.copy(),
            camera=self.camera.copy(), direction=self.direction.copy(), clear=self.formation_clear()))
        return plan


class AvoidanceTransitionTests(unittest.TestCase):
    def test_retreat_responds_to_lagging_party_and_releases_after_fresh_quiet_ground(self):
        world = RetreatWorld(self)
        leader_clear_while_followers_threatened = False
        settled = None
        for _ in range(32):
            plan = world.step()
            self.assertNotEqual(plan.purpose, 'fight', 'Retreat forced the party back toward the warning')
            self.assertLessEqual(world.direction[1], 0., 'Movement reversed toward the old fight position')
            if world.clearance(world.leader) >= 95 and not world.formation_clear():
                leader_clear_while_followers_threatened = True
                self.assertGreater(np.linalg.norm(world.direction), 0., 'Steering stopped with a follower still exposed')
            if plan.state == 'holding' and not np.linalg.norm(world.direction):
                settled = world.now
                break
            world.advance()
        self.assertTrue(leader_clear_while_followers_threatened)
        self.assertIsNotNone(settled, 'Retreat kept chasing its old destination')
        self.assertTrue(world.formation_clear())
        self.assertGreater(np.linalg.norm(world.leader - world.old_goal), 150.)
        self.assertLess(world.camera[1], 900., 'Steering did not change the camera/map relationship')
        self.assertTrue(world.hold.active, 'Settling should briefly retain a centred contact')
        stopped_at = world.leader.copy()
        for _ in range(3):
            world.advance()
            plan = world.step()
            self.assertEqual(world.runner.positioning.phase, 'escape')
            self.assertNotEqual(plan.purpose, 'fight')
            np.testing.assert_allclose(world.leader, stopped_at)

        # Finish the cast only after observing formation clearance and settled
        # steering. A single quiet frame cannot authorize release or return.
        world.warning = False
        quiet_at = world.now
        for _ in range(14):
            world.advance()
            plan = world.step()
            self.assertNotEqual(plan.purpose, 'fight')
            np.testing.assert_allclose(world.leader, stopped_at)
            if world.runner.positioning.phase == 'idle':
                break
            self.assertFalse(world.hold.active and np.linalg.norm(world.direction))
        self.assertEqual(world.runner.positioning.phase, 'idle')
        self.assertGreaterEqual(world.now - quiet_at, 1.5)
        self.assertFalse(world.hold.active, 'Quiet learned retreat did not release to existing Auto')
        self.assertEqual(world.touches[-1][1], 1)
        self.assertEqual(sum(action == 0 for _, action, _, _ in world.touches), 1)

    def test_stale_capture_and_stop_release_an_active_retreat(self):
        for interruption in ('stale-capture', 'stop'):
            with self.subTest(interruption=interruption):
                world = RetreatWorld(self)
                world.step()
                self.assertTrue(world.hold.active)
                self.assertGreater(np.linalg.norm(world.direction), 0.)
                world.advance()
                if interruption == 'stale-capture':
                    world.step(age=1.2)
                else:
                    world.control.stop.set()
                    world.hold.tick()  # No fresh frame is needed for Stop.
                    touches_after_stop = len(world.touches)
                    try:
                        world.step()
                    except Stopped:
                        pass
                    self.assertEqual(len(world.touches), touches_after_stop)
                self.assertFalse(world.hold.active)
                self.assertEqual(world.touches[-1][1], 1)
                stopped_at = world.leader.copy()
                world.advance(.8)
                np.testing.assert_allclose(world.leader, stopped_at)


if __name__ == '__main__':
    unittest.main()
