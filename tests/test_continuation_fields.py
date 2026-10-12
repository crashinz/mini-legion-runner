"""Current-frame field reuse must preserve ordered retreat decisions."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from legion import avoidance, positions
from legion.avoidance import DodgePlan
from legion.positions import PositionController
from test_positions import scene


class ContinuationFieldsTests(unittest.TestCase):
    def setup_case(self, kind='open'):
        image, view, nav = scene()
        danger = np.zeros_like(view.walkable)
        danger[700:850, 300:480] = 255
        anchor, party, preferred = (390, 650), ((390, 710),), (390, 540)
        if kind in ('wall', 'blocked'):
            view.walkable[:] = 0
            view.walkable[520:900, 360:421] = 255
        if kind == 'blocked':
            view.walkable[610:640, :] = 0
        if kind == 'retained':
            preferred = (390, 410)
        if kind == 'reverse':
            preferred = (390, 820)
        plan = DodgePlan('clear', danger, anchor, party=party, leader_verified=True)
        controller = PositionController(None, nav, party_radius=50, gather_enabled=True)
        controller.planning_intervals = [.4]
        controller.escape_episode_direction = np.array([0., -1.])
        return image, view, plan, controller, preferred

    def test_ordered_queries_and_decisions_equal_unprepared_queries(self):
        # The reference arm invokes the same public selector with no prepared
        # fields. Both arms still execute real terrain and formation predicates.
        choose = avoidance.choose_destination
        for kind in ('open', 'retained', 'wall', 'blocked', 'reverse'):
            outputs, traces = [], []
            for reuse in (False, True):
                image, view, plan, controller, preferred = self.setup_case(kind)
                calls = []
                def select(*args, **kwargs):
                    routes = kwargs.get('routes')
                    calls.append((routes[0].copy(), routes[1].copy(),
                                  kwargs['retain_preferred'], args[8]))
                    if not reuse:
                        kwargs.pop('prepared_fields', None)
                    return choose(*args, **kwargs)
                with patch.object(positions, 'choose_destination', side_effect=select):
                    result = controller.continue_escape(image, plan, view, plan.danger,
                                                        preferred, 'continuation')
                outputs.append(None if result is None else
                               (result.destination, result.whole_party_clear,
                                result.leader_verified, result.automatic_target))
                traces.append(calls)
            with self.subTest(kind=kind):
                self.assertEqual(outputs[0], outputs[1])
                self.assertEqual(len(traces[0]), len(traces[1]))
                for before, after in zip(*traces):
                    np.testing.assert_array_equal(before[0], after[0])
                    np.testing.assert_array_equal(before[1], after[1])
                    self.assertEqual(before[2:], after[2:])
                if kind in ('wall', 'blocked'):
                    self.assertEqual(len(traces[1]), 3, 'Exercise every ordered fallback')

    def test_all_fallbacks_share_one_local_field_preparation(self):
        image, view, plan, controller, preferred = self.setup_case('blocked')
        with patch.object(cv2, 'distanceTransform', wraps=cv2.distanceTransform) as distance, \
             patch.object(cv2, 'erode', wraps=cv2.erode) as erode, \
             patch.object(positions, 'choose_destination', wraps=positions.choose_destination) as choose:
            result = controller.continue_escape(image, plan, view, plan.danger, preferred, 'test')
        self.assertIsNone(result)
        self.assertEqual(choose.call_count, 3)
        self.assertEqual(distance.call_count, 1)
        self.assertEqual(erode.call_count, 1)
        fields = [call.kwargs['prepared_fields'] for call in choose.call_args_list]
        self.assertTrue(all(row is fields[0] for row in fields))

    def test_update_reuses_its_actual_projected_hazard_clearance(self):
        image, view, plan, controller, _ = self.setup_case()
        controller.profile = dict(source='Go-route', fight=[390, 650], escape=[390, 540])
        warning = replace(plan, state='candidate', destination=(582, 650),
                          mapped_ground=view.walkable, screen_to_map=view.screen_to_map,
                          automatic_target=True)
        with patch.object(cv2, 'distanceTransform', wraps=cv2.distanceTransform) as distance, \
             patch.object(cv2, 'erode', wraps=cv2.erode) as erode, \
             patch.object(controller, 'continue_escape', wraps=controller.continue_escape) as extend:
            result = controller.update(image, warning, view, 10, warning_seen=9.8, captured=9.8)
        self.assertEqual(extend.call_count, 1)
        self.assertIsNotNone(extend.call_args.kwargs['clearance'])
        self.assertEqual(distance.call_count, 1)
        self.assertEqual(erode.call_count, 1)
        self.assertEqual(result.state, 'candidate')
        self.assertEqual(controller.warning_at, 9.8)
        self.assertEqual(controller.escape_source_at, 9.8)
        self.assertIsNone(controller.last_escape_input)

    def test_next_call_recomputes_after_same_array_terrain_changes(self):
        image, view, plan, controller, preferred = self.setup_case('retained')
        with patch.object(positions, 'prepare_destination_fields', wraps=positions.prepare_destination_fields) as fields:
            first = controller.continue_escape(image, plan, view, plan.danger, preferred, 'first')
            view.walkable[:] = 0
            second = controller.continue_escape(image, plan, view, plan.danger, preferred, 'second')
        self.assertIsNotNone(first)
        self.assertIsNone(second)
        self.assertEqual(fields.call_count, 2, 'A later observation must not reuse earlier safe fields')

    def test_ground_tap_visibility_path_keeps_default_preparation(self):
        image, view, plan, controller, preferred = self.setup_case()
        controller.gather_enabled = False
        with patch.object(positions, 'choose_destination', wraps=positions.choose_destination) as choose:
            controller.continue_escape(image, plan, view, plan.danger, preferred, 'tap')
        self.assertEqual(choose.call_count, 1)
        self.assertIsNone(choose.call_args.kwargs['prepared_fields'])
        self.assertIsNotNone(choose.call_args.args[7])

    def test_unmapped_visual_route_keeps_original_ground_evidence(self):
        image, _, plan, _, _ = self.setup_case()
        allowed = avoidance.world_mask(image.size, None)
        # The visual route permits traversing a warning; `safe` alone cannot
        # replace its original plausible-floor mask along that segment.
        floor = allowed.copy()
        floor[700:850, 300:480] = 0
        with patch.object(avoidance, 'plausible_ground', return_value=floor):
            expected = avoidance.choose_destination(image, allowed, plan.danger,
                plan.anchor, plan.party, 50)
            fields = avoidance.prepare_destination_fields(image, allowed, plan.danger)
            actual = avoidance.choose_destination(image, allowed, plan.danger,
                plan.anchor, plan.party, 50, prepared_fields=fields)
        self.assertIsNotNone(expected[0])
        self.assertEqual(actual, expected)


if __name__ == '__main__':
    unittest.main()
