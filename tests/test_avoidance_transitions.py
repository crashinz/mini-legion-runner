"""Action-sensitive retreat simulation across the production controllers.

Perception supplies a known open map and observed party positions. Real runner
dispatch, positioning, joystick geometry, retry limits, and held-contact safety
drive the world; this is not recorded open-loop movement or a live-game claim.
"""
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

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
        self.warning_confirmed = True
        self.joystick_visible = True
        self.motion_scale = 1.
        self.mapped = True
        self.floor_visible = True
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

    def use_source_confirmation(self, captured):
        self.confirmation = captured
        self.runner.warning_scanner = SimpleNamespace(
            last_confirmation=lambda: self.confirmation,
            evidence=lambda *args: (None, None), events=lambda: [],
            set_reference=lambda *args: None, stats=lambda: {})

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
        self.leader += self.direction * 100. * moving * self.motion_scale
        for follower, speed in zip(self.followers, (90., 85.)):
            follower += self.direction * speed * moving * self.motion_scale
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
        if self.joystick_visible:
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
        self.observer.current_view = (MapView(matrix, self.walkable, 30, 0.,
            background if self.floor_visible else None) if self.mapped else None)
        self.observer.raw_warning = self.mask
        return image

    def observe(self, *args):
        x, y = self.anchor
        threatened = bool(self.mask[y, x])
        danger = self.mask if threatened else np.zeros_like(self.mask)
        state = ('candidate' if self.warning_confirmed else 'checking') if threatened else 'clear'
        if state == 'candidate' and not self.mapped:
            state = 'blocked'  # Confirmed danger cannot supply an unregistered route.
        return DodgePlan(state, danger, self.anchor,
            (x, y - 300) if state == 'candidate' else None, party=self.party,
            mapped_ground=self.walkable if self.mapped else None,
            screen_to_map=self.observer.current_view.screen_to_map if self.mapped else None,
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
    def test_unstarted_retreat_retries_before_bound_but_not_after_late_map_restoration(self):
        for restored_at, should_start in ((12.9, True), (13.4, False)):
            with self.subTest(restored_at=restored_at):
                world = RetreatWorld(self)
                world.floor_visible = False
                world.joystick_visible = False
                world.use_source_confirmation(10.)
                world.step()
                self.assertEqual(world.touches, [], 'Missing joystick must withhold the first contact')
                self.assertEqual(world.runner.positioning.phase, 'escape')
                self.assertIsNone(world.runner.movement.pending)

                world.warning = False
                world.mapped = False
                world.advance(restored_at - world.now - .2)
                world.step()
                world.mapped = True
                world.joystick_visible = True
                world.advance(.2)
                restored = world.step()
                position = world.runner.positioning
                if should_start:
                    self.assertIsNotNone(restored.destination)
                    self.assertGreater(np.linalg.norm(world.direction), 0.)
                    self.assertIsNone(position.steering_stopped_at)
                else:
                    self.assertIsNone(restored.destination, 'Restored map started an expired, never-sent retreat')
                    self.assertEqual(world.touches, [])
                    self.assertIsNotNone(position.steering_stopped_at)
                    self.assertIsNone(position.last_escape_input)
                    self.assertEqual(position.phase, 'escape', 'Cancellation is not proof of quiet ground')
                    # A new source, unlike map recovery alone, can rearm escape.
                    world.warning = True
                    world.advance(.1)
                    world.confirmation = world.now
                    renewed = world.step()
                    self.assertIsNotNone(renewed.destination)
                    self.assertGreater(np.linalg.norm(world.direction), 0.)

    def test_new_unmapped_confirmation_vetoes_no_start_cancellation_without_renewing_old_hazard(self):
        world = RetreatWorld(self)
        world.floor_visible = False
        world.joystick_visible = False
        world.use_source_confirmation(10.)
        world.step()
        position = world.runner.positioning
        old_hazard = position.hazard.copy()
        world.mapped = False
        world.advance(3.4)
        world.confirmation = 13.1
        world.step()
        self.assertIsNone(position.steering_stopped_at)
        self.assertEqual(position.warning_at, 10., 'Unmapped evidence must not renew the old hazard geometry')
        np.testing.assert_array_equal(position.hazard, old_hazard)

        # A repeat of the independently confirmed source remains recent for
        # its existing window; consuming it again cannot reset that window.
        world.advance(.4)
        world.step()
        self.assertIsNone(position.steering_stopped_at)
        world.warning = False
        world.advance(1.1)
        world.step()
        self.assertIsNone(position.steering_stopped_at)
        world.advance(.9)
        world.step()
        self.assertIsNotNone(position.steering_stopped_at)
        self.assertEqual(position.warning_at, 10.)
        world.mapped = True
        world.joystick_visible = True
        world.advance(.2)
        restored = world.step()
        self.assertIsNone(restored.destination)
        self.assertEqual(world.touches, [])

    def test_accepted_ground_escape_is_recorded_once_and_not_cancelled_as_never_started(self):
        world = RetreatWorld(self)
        world.use_source_confirmation(10.)
        runner = world.runner
        runner.cfg['avoidance_input'] = 'Ground taps'
        runner.held_joystick = None
        runner.positioning.gather_enabled = False
        taps = []

        def tap(x, y):
            taps.append((world.now, x, y))
            target = np.array([x, y]) + world.camera
            vector = target - world.leader
            vector /= np.linalg.norm(vector)
            world.leader += vector * 20.
            for follower in world.followers:
                follower += vector * 16.
            world.camera = np.array([0., 1000.]) + .4 * (world.leader - np.array([390., 1735.]))

        runner.adb.tap = tap
        with patch.object(runner.positioning, 'input_sent', wraps=runner.positioning.input_sent) as accepted:
            world.step()
            self.assertEqual(len(taps), 2)
            accepted.assert_called_once()
        self.assertEqual(runner.positioning.last_escape_input, 10.)

        # The actual taps change leader/camera positions, allowing the real
        # verifier to observe progress on two fresh frames before its timeout.
        world.warning = False
        for _ in range(2):
            world.advance(.2)
            world.step()
        self.assertTrue(any('Movement observed:' in str(item) for item in world.logs))
        self.assertIsNone(runner.movement.unverified_since)
        world.advance(2.9)
        continued = world.step()
        self.assertIsNotNone(continued.destination)
        self.assertGreater(len(taps), 2)
        self.assertIsNone(runner.positioning.steering_stopped_at)

    def test_delayed_new_confirmation_restarts_cancelled_retreat_after_map_returns(self):
        for outage in (False, True):
            with self.subTest(map_outage=outage):
                world = RetreatWorld(self)
                world.motion_scale = 0.
                world.floor_visible = False
                # Source capture and runner consumption are independent. The
                # scanner publishes this known geometry; the real Runner,
                # MovementVerifier and positioning decide whether to steer.
                confirmation = 10.
                world.runner.warning_scanner = SimpleNamespace(
                    last_confirmation=lambda: confirmation,
                    evidence=lambda *args: (None, None), events=lambda: [],
                    set_reference=lambda *args: None, stats=lambda: {})
                world.step()
                self.assertGreater(np.linalg.norm(world.direction), 0.)

                world.warning = False
                world.mapped = not outage
                world.advance(3.4)
                stopped = world.step(age=.3)  # Quiet source 13.1, consumed 13.4.
                position = world.runner.positioning
                self.assertEqual(stopped.state, 'holding')
                self.assertAlmostEqual(position.steering_stopped_at, 13.4)
                self.assertEqual(position.warning_at, 10.)
                np.testing.assert_allclose(world.direction, 0.)

                # A new flash captured before cancellation finishes analysis
                # afterwards. Map restoration must not turn this fresh warning
                # into the cancelled route's old evidence.
                confirmation = 13.3
                world.warning = True
                world.mapped = True
                world.advance(.1)
                fresh = world.step(age=.2)  # New source 13.3, consumed 13.5.
                self.assertIsNotNone(fresh.destination)
                self.assertGreater(np.linalg.norm(world.direction), 0.)
                self.assertIsNone(position.steering_stopped_at)
                self.assertAlmostEqual(position.warning_at, 13.3)
                self.assertAlmostEqual(position.phase_at, 13.5)

                # Camera-corrected copies of that same flash may sustain this
                # attempt, but must not renew its confirmation or start time.
                for _ in range(3):
                    world.advance(.2)
                    world.step()
                    self.assertAlmostEqual(position.warning_at, 13.3)
                    self.assertAlmostEqual(position.phase_at, 13.5)

    def test_failed_retreat_cannot_hide_checking_warning_from_skull_inspection(self):
        world = RetreatWorld(self)
        world.motion_scale = 0.
        world.floor_visible = False
        world.step()
        world.warning = False
        for _ in range(17):
            world.advance()
            world.step()
        self.assertIsNotNone(world.runner.positioning.steering_stopped_at)
        world.advance(6.)
        self.assertFalse(world.hold.active)

        # The old cast has expired, but a new raw warning is still being
        # checked while localization is absent. This is not quiet evidence.
        world.warning = True
        world.warning_confirmed = False
        world.mapped = False
        world.observer.confirmed_at = None
        runner = world.runner
        runner.cfg.update(mode='Detect completion', max_wait=100)
        policy = runner.panel_policy
        policy.changed(True, world.now)
        policy.boss_seen = True
        policy.boss_absent_since = world.now - 7.
        runner.toggle_boss_panel = Mock(return_value=False)
        runner.wait_combat_frame = world.control.check
        stop_at = world.now + 4.2

        def screen():
            world.advance()
            if world.now >= stop_at:
                world.control.stop.set()
                world.check()
            image = world.frame()
            runner.capture_started = world.now
            runner.last_image = image
            return image

        runner.screen = screen
        # Perception supplies the absent HUD and fresh warning frames. The
        # real combat loop, retreat handoff, and PanelPolicy decide inspection.
        with patch('legion.engine.time.monotonic', side_effect=lambda: world.now), \
                patch('legion.engine.boss_bar', return_value=False), \
                patch('legion.preclear.enemy_bars', return_value=0):
            with self.assertRaises(Stopped):
                runner.wait_with_avoidance(0)
        runner.toggle_boss_panel.assert_not_called()
        self.assertEqual(runner.last_warning_state, 'checking')
        self.assertIsNone(policy.inspection_quiet_since)
        self.assertFalse(world.hold.active)

    def test_failed_retreat_stops_old_direction_and_does_not_resume_after_map_returns(self):
        for outage in (False, True):
            with self.subTest(map_outage=outage):
                world = RetreatWorld(self)
                # An ignored joystick command or an unregistered map cannot
                # establish progress. Covered old ground cannot prove safety.
                world.motion_scale = 0.
                world.floor_visible = False
                world.step()
                self.assertTrue(world.hold.active)
                self.assertGreater(np.linalg.norm(world.direction), 0.)
                world.warning = False
                world.mapped = not outage
                for _ in range(17):
                    world.advance()
                    plan = world.step()
                self.assertTrue(any('Movement unverified' in str(x) for x in world.logs))
                if outage:
                    world.mapped = True
                    world.advance()
                    plan = world.step()
                self.assertIsNone(plan.destination, 'A failed attempt kept chasing its remembered destination')
                self.assertEqual(plan.state, 'holding')
                self.assertFalse(world.hold.active, 'Unverified retreat must not suppress Auto with centred input')
                np.testing.assert_allclose(world.direction, 0.)

                # Restored localization/input responsiveness must not rearm
                # the failed goal. Observation continues without parked input.
                world.mapped = True
                world.motion_scale = 1.
                stopped_at = world.leader.copy()
                while world.now < 18.2:
                    world.advance()
                    plan = world.step()
                    self.assertIsNone(plan.destination)
                    self.assertNotEqual(plan.purpose, 'fight')
                    np.testing.assert_allclose(world.leader, stopped_at)
                self.assertFalse(world.hold.active)
                self.assertEqual(world.runner.positioning.phase, 'escape')
                self.assertFalse(world.formation_clear(), 'The test must not confuse release with safety proof')

                # A genuinely new cast can start another bounded attempt.
                world.warning = True
                world.advance()
                plan = world.step()
                self.assertIsNotNone(plan.destination)
                self.assertGreater(np.linalg.norm(world.direction), 0.)

    def test_failed_movement_does_not_cancel_active_or_briefly_flashing_warning(self):
        world = RetreatWorld(self)
        world.motion_scale = 0.
        world.floor_visible = False
        for _ in range(18):
            world.step()
            self.assertGreater(np.linalg.norm(world.direction), 0.)
            world.advance()
        self.assertTrue(any('Movement unverified' in str(x) for x in world.logs))
        for _ in range(2):
            world.warning = False
            for _ in range(4):
                world.step()
                self.assertGreater(np.linalg.norm(world.direction), 0.)
                world.advance()
            world.warning = True
            world.step()
            self.assertGreater(np.linalg.norm(world.direction), 0.)
            world.advance()

    def test_retreat_responds_to_lagging_party_and_releases_after_fresh_quiet_ground(self):
        world = RetreatWorld(self)
        leader_clear_while_followers_threatened = False
        settled = None
        # Revalidate before short-route contact budgets expire. Separate tests
        # cover a stalled controller releasing instead of oversteering.
        for _ in range(64):
            plan = world.step()
            self.assertNotEqual(plan.purpose, 'fight', 'Retreat forced the party back toward the warning')
            self.assertLessEqual(world.direction[1], 0., 'Movement reversed toward the old fight position')
            if world.clearance(world.leader) >= 95 and not world.formation_clear():
                leader_clear_while_followers_threatened = True
                self.assertGreater(np.linalg.norm(world.direction), 0., 'Steering stopped with a follower still exposed')
            if plan.state == 'holding' and not np.linalg.norm(world.direction):
                settled = world.now
                break
            world.advance(.1)
        self.assertTrue(leader_clear_while_followers_threatened)
        self.assertIsNotNone(settled, 'Retreat kept chasing its old destination')
        self.assertTrue(world.formation_clear())
        self.assertGreater(np.linalg.norm(world.leader - world.old_goal), 150.)
        self.assertLess(world.camera[1], 900., 'Steering did not change the camera/map relationship')
        self.assertGreaterEqual(world.now-world.runner.positioning.warning_at, 2.5)
        self.assertFalse(world.hold.active, 'Old warning memory must not keep suppressing attacks after clearance')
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
