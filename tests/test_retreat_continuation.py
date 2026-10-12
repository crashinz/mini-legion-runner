"""An accepted intermediate escape cannot become a permanent unsafe waypoint."""
import unittest

import numpy as np

from legion.avoidance import DodgePlan
from legion.positions import PositionController
from test_avoidance_transitions import RetreatWorld
from test_positions import scene


class RetreatContinuationTests(unittest.TestCase):
    def world(self):
        world = RetreatWorld(self)
        navigator = world.runner.positioning.navigator
        world.runner.positioning = PositionController(None, navigator, party_radius=50,
                                                       gather_enabled=True)
        # A first partial escape clears the leader only a little; followers
        # still require a farther route. This is legal progressive planning.
        observe = world.observe

        def partial(*args):
            plan = observe(*args)
            if plan.state == 'candidate':
                plan.destination = (plan.anchor[0], plan.anchor[1]-135)
                plan.automatic_target = True
            return plan

        world.observer.update = partial
        world.floor_visible = False  # No independent proof that the old floor is quiet.
        world.use_source_confirmation(10.)
        first = world.step()
        self.assertEqual(first.state, 'candidate')
        self.assertTrue(world.hold.active)
        self.assertGreater(np.linalg.norm(world.direction), 0)
        self.assertFalse(world.formation_clear())
        world.warning = False
        return world

    def test_flash_off_replans_from_unsafe_intermediate_point_and_moves_followers_clear(self):
        world = self.world()
        controller = world.runner.positioning
        phase, warning = controller.phase_at, controller.warning_at
        # Supply observations before even the existing 100ms short-route cap;
        # expiry/no-map cases below separately exercise contact cancellation.
        world.advance(.05)
        continuation = world.step()
        self.assertEqual(continuation.state, 'candidate')
        self.assertTrue(continuation.automatic_target)
        self.assertIn('intermediate', continuation.reason)
        self.assertGreater(np.linalg.norm(world.direction), 0)
        self.assertFalse(world.formation_clear())
        for _ in range(99):
            world.advance(.05)
            world.step()
            if world.formation_clear():
                break
        self.assertTrue(world.formation_clear(), 'Follower positions never escaped the known world hazard')
        self.assertEqual(controller.phase_at, phase)
        self.assertEqual(controller.warning_at, warning)
        self.assertGreater(len([row for row in world.touches if row[1] == 2]), 5)
        # Renewals use the actual held contact and refreshed route, not repeated
        # downs or a fabricated movement/progress counter.
        self.assertEqual(sum(row[1] == 0 for row in world.touches), 1)

    def test_expired_retreat_does_not_replan_or_restart_contact(self):
        world = self.world()
        controller = world.runner.positioning
        original_phase = controller.phase_at
        world.advance(6.1)
        result = world.step()
        self.assertIsNone(result.destination)
        self.assertNotEqual(result.state, 'candidate')
        self.assertEqual(controller.phase_at, original_phase)
        self.assertTrue(np.all(world.direction == 0))

    def test_partial_escape_continues_for_followers_at_slower_frame_cadence(self):
        world = self.world()
        controller = world.runner.positioning
        warning, phase = controller.warning_at, controller.phase_at
        # This deliberately outlasts the first short waypoint allowance.
        # Subsequent routes/formation come from real PositionController and
        # choose_destination, and bodies move only from delivered contacts.
        for gap in (.3, .4, .5)*5:
            world.advance(gap)
            centres = world.hold.snapshot()['contacts']['centred_move']
            world.step(age=.3)
            if not world.formation_clear():
                self.assertEqual(world.hold.snapshot()['contacts']['centred_move'], centres,
                                 'An exposed follower was replaced by centered camping')
            self.assertLessEqual(world.direction[1], 0., 'Continuation reversed toward the threat')
            if world.formation_clear():break
        self.assertTrue(world.formation_clear(), 'Cadence-aware continuation did not move the observed followers clear')
        self.assertEqual((controller.warning_at, controller.phase_at), (warning, phase))

    def test_missing_current_map_or_leader_withholds_continuation(self):
        for missing in ('map', 'leader', 'walkable route'):
            with self.subTest(missing=missing):
                world = self.world()
                world.advance(.1)
                if missing == 'map':
                    world.mapped = False
                elif missing == 'walkable route':
                    world.walkable[:] = 0
                else:
                    observe = world.observer.update

                    def unverified(*args):
                        plan = observe(*args)
                        plan.leader_verified = False
                        return plan

                    world.observer.update = unverified
                    world.observer.leader_verified = False
                result = world.step()
                self.assertIsNone(result.destination)
                self.assertNotEqual(result.state, 'candidate')
                self.assertTrue(np.all(world.direction == 0))

    def test_replanned_route_still_cannot_renew_contact_from_stale_pixels(self):
        world = self.world()
        world.advance(.1)
        before = list(world.touches)
        world.step(age=.5)
        self.assertEqual(world.touches, before)
        world.advance(.2)
        self.assertFalse(world.hold.active)
        self.assertTrue(np.all(world.direction == 0))

    def test_safe_remembered_endpoint_releases_when_current_leader_is_unverified(self):
        world = RetreatWorld(self)
        world.floor_visible = False
        world.use_source_confirmation(10.)
        first = world.step()
        self.assertEqual(first.state, 'candidate')
        self.assertTrue(world.hold.active)
        controller = world.runner.positioning
        clocks = (controller.phase_at, controller.warning_at, controller.escape_source_at)
        old_goal = controller.profile['escape'].copy()
        world.warning = False
        world.observer.leader_verified = False
        world.advance(.1)
        moves = world.hold.snapshot()['contacts']['directional_move']
        lost = world.step()
        self.assertIsNone(lost.destination, 'A safe old endpoint still needs a current verified leader')
        self.assertNotEqual(lost.state, 'candidate')
        self.assertFalse(world.hold.active)
        self.assertEqual(world.hold.snapshot()['contacts']['directional_move'], moves)
        self.assertEqual(world.hold.snapshot()['contacts']['centred_move'], 0)
        self.assertEqual((controller.phase_at, controller.warning_at, controller.escape_source_at), clocks)
        self.assertEqual(controller.profile['escape'], old_goal)
        self.assertIsNone(controller.steering_stopped_at, 'A temporary missing leader must not retire the source episode')
        # A genuinely verified current frame can resume the same episode,
        # through the existing cooldown and route checks, without new clocks.
        world.observer.leader_verified = True
        world.advance(.6)
        resumed = world.step()
        self.assertEqual(resumed.state, 'candidate')
        self.assertTrue(world.hold.active)
        self.assertEqual((controller.phase_at, controller.warning_at, controller.escape_source_at), clocks)

    def test_already_clear_formation_settles_without_replanning_unsafe_old_goal(self):
        image, view, navigator = scene()
        danger = np.zeros_like(view.walkable)
        danger[500:700, 400:600] = 255
        controller = PositionController(None, navigator, gather_enabled=True)
        controller.update(image, DodgePlan('candidate', danger, (500, 600), (350, 600),
                                           leader_verified=True), view, 10, warning_seen=10)
        clear = DodgePlan('clear', np.zeros_like(danger), (150, 400),
                         party=((150, 500),), leader_verified=True)
        # Both observed bodies are over250px clear; the old intermediate point
        # is only50px clear. Rejecting that point must not start another move.
        first = controller.update(image, clear, view, 10.5)
        self.assertIsNone(first.destination)
        self.assertNotEqual(first.state, 'candidate')
        settled = controller.update(image, clear, view, 11.8)
        self.assertEqual(settled.state, 'holding')
        self.assertIsNone(settled.destination)


if __name__ == '__main__':
    unittest.main()
