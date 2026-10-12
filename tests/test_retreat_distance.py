"""Spatial continuation controls, using unchanged route and source permissions."""
import math
import unittest

import cv2
import numpy as np

from legion.avoidance import DodgePlan
from legion.positions import PositionController
from test_avoidance_transitions import RetreatWorld
from test_positions import scene


class RetreatDistanceTests(unittest.TestCase):
    def setup_route(self):
        image, view, nav = scene()
        danger = np.zeros_like(view.walkable)
        danger[700:850, 300:480] = 255
        plan = DodgePlan('clear', danger, (390, 650), party=((390, 710),),
                         leader_verified=True)
        controller = PositionController(None, nav, party_radius=50, gather_enabled=True)
        controller.planning_intervals = [.4]
        controller.escape_episode_direction = np.array([0., -1.])
        return image, view, plan, controller

    def test_adequate_current_endpoint_is_retained(self):
        image, view, plan, controller = self.setup_route()
        target = (390, 410)
        result = controller.continue_escape(image, plan, view, plan.danger, target, 'test')
        self.assertEqual(result.destination, target)
        self.assertTrue(result.leader_verified)

    def test_stopping_reserve_checks_actual_follower_margin(self):
        image, view, plan, controller = self.setup_route()
        # Hazard starts at700. Follower710 must reach565 (135px clear),
        # after the45px reserve: endpoint460 passes,461 falls one pixel short.
        clearance = cv2.distanceTransform((plan.danger == 0).astype(np.uint8), cv2.DIST_L2, 5)
        self.assertEqual(controller.arrival_clear([(390, 460), (390, 461)], plan, view,
                                                 clearance).tolist(), [True, False])
        view.walkable[565, 390] = 0
        self.assertFalse(controller.arrival_clear([(390, 460)], plan, view, clearance)[0])

    def test_near_wall_retains_useful_short_partial_route(self):
        image, view, plan, controller = self.setup_route()
        # Only a short north corridor is reachable. Longer candidates cannot
        # jump the wall, but the existing partial-progress rule still helps.
        view.walkable[:] = 0
        view.walkable[520:900, 360:421] = 255
        result = controller.continue_escape(image, plan, view, plan.danger,
                                            (390, 540), 'test')
        self.assertIsNotNone(result)
        self.assertLess(math.dist(result.destination, plan.anchor), 45+480*.4)
        self.assertLess(result.destination[1], plan.anchor[1])
        self.assertGreaterEqual(result.destination[1], 520)
        clearance = cv2.distanceTransform((plan.danger == 0).astype(np.uint8), cv2.DIST_L2, 5)
        self.assertFalse(controller.arrival_clear([result.destination], plan, view, clearance)[0])
        view.walkable[610:640, :] = 0
        self.assertIsNone(controller.continue_escape(image, plan, view, plan.danger,
                                                     (390, 540), 'test'))

    def test_cadence_uses_fresh_distinct_sources_and_resets_after_gaps(self):
        image, view, plan, controller = self.setup_route()
        plan.danger[:] = 0
        controller.planning_intervals = []
        controller.update(image, plan, view, 10, captured=9.7)
        controller.update(image, plan, view, 10.5, captured=10.2)
        self.assertEqual(controller.planning_intervals, [.5])
        controller.update(image, plan, view, 10.55, captured=10.2)
        self.assertEqual(controller.planning_intervals, [.5])
        controller.update(image, plan, view, 11.2, captured=10.9)
        self.assertEqual(controller.planning_intervals, [])
        controller.update(image, plan, view, 11.5, captured=11.2)
        self.assertEqual(len(controller.planning_intervals), 1)
        controller.update(image, plan, view, 11.6, captured=11.)
        self.assertIsNone(controller.planning_sample)
        self.assertEqual(controller.planning_intervals, [])

    def test_map_scale_converts_cadence_world_travel_to_screen_distance(self):
        image, view, plan, controller = self.setup_route()
        plan.party = ()
        # Endpoint245px away covers400ms+reserve atscale1, but a120px
        # endpoint covers the same world travel when each pixel is4worldpx.
        view.screen_to_map[:2, :2] *= 4
        target = (390, 500)
        result = controller.continue_escape(image, plan, view, plan.danger, target, 'test')
        self.assertEqual(result.destination, target)

    def wall_world(self):
        world = RetreatWorld(self)
        world.hazard_bounds = (330., 1650., 500., 1810.)
        world.leader = np.array([720., 1735.])
        world.followers = [np.array([580., 1735.]), np.array([590., 1735.])]
        world.walkable[:, 745:] = 0
        world.floor_visible = False
        world.use_source_confirmation(10.)
        world.frame()
        controller = PositionController(None, world.runner.positioning.navigator,
                                        party_radius=50, gather_enabled=True)
        controller.phase = 'escape'
        controller.phase_at = controller.escape_source_at = controller.warning_at = 10.
        controller.input_episode_at = 10.
        controller.last_escape_input = 11.3
        controller.last_escape_direction = np.array([1., 0.])
        controller.escape_episode_direction = np.array([1., 0.])
        controller.auto_goal = np.array([735., 1735.])
        controller.hazard = world.mask.copy()
        controller.hazard_matrix = world.observer.current_view.screen_to_map.copy()
        world.runner.positioning = controller
        world.now = 11.5  # Wall reached1.5s after the actual warning source.
        return world

    def test_delayed_wall_arrival_gathers_with_real_directional_contacts(self):
        world = self.wall_world()
        controller = world.runner.positioning
        self.assertFalse(world.formation_clear())
        first = world.step(age=.3)
        self.assertEqual(first.purpose, 'gather')
        self.assertEqual(first.gather_until,12.5)
        self.assertGreater(world.direction[0], 0)
        # Synthetic wall collision stops the leader; followers move only while
        # actual contacts steer, at their independently specified model speeds.
        for gap in (.3, .4, .3):
            moving = min(gap, max(0., world.hold.deadline-world.now)) if world.hold.active else 0.
            world.leader[0] = min(740., world.leader[0]+world.direction[0]*100*moving)
            for follower, speed in zip(world.followers, (90., 85.)):
                follower += world.direction*speed*moving
            world.now += gap
            world.hold.tick()
            world.step(age=.3)
        self.assertTrue(world.formation_clear())
        self.assertEqual(controller.warning_at, 10.)
        self.assertEqual(world.hold.snapshot()['contacts']['centred_move'], 0)
        self.assertEqual(world.hold.snapshot()['contacts']['down'], 1,
                         'Fresh wall observations fragmented one gathering contact')
        self.assertFalse(world.hold.active, 'Expired original source kept gathering at the wall')

    def test_gather_still_releases_on_missing_map_stale_pixels_and_pause(self):
        for condition in ('map','stale','pause'):
            with self.subTest(condition=condition):
                world=self.wall_world()
                self.assertEqual(world.step(age=.3).purpose,'gather')
                self.assertTrue(world.hold.active)
                world.now+=.3
                if condition=='map':
                    world.mapped=False
                    world.step(age=.3)
                elif condition=='stale':
                    before=len(world.touches)
                    world.step(age=.5)
                    self.assertEqual(len(world.touches),before)
                    world.now=12.06
                    world.hold.tick()
                else:
                    world.control.paused.set()
                    world.hold.tick()
                self.assertFalse(world.hold.active)


if __name__ == '__main__':
    unittest.main()
