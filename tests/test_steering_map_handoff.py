"""Exact accepted registration saves work, without choosing another capture."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from legion.engine import Runner, RunError, SetupError
from legion.steering import refresh_escape
from legion.warning_scan import FastWarningScanner
from test_avoidance_transitions import RetreatWorld
from test_runner import config, Device, FastControl
import test_steering as scenes


class SteeringMapHandoffTests(unittest.TestCase):
    def scanner(self):
        with patch('legion.warning_scan.threading.Thread.start'):
            scanner = FastWarningScanner(SimpleNamespace(latest=lambda **kwargs: None), None)
        scanner.thread = Mock()
        self.addCleanup(scanner.close)
        return scanner

    def publish(self, scanner, image, view, captured):
        with patch('legion.warning_scan.SceneryReference') as seed:
            seed.return_value.usable.return_value = False
            scanner.set_reference(image, view, captured)

    def runner_scene(self):
        old, view, plan = scenes.SteeringTests().scene()
        fresh = old.copy()
        runner = Runner(Device([]), config(), FastControl())
        runner.avoidance_mode = 'Dodge'
        runner.held_joystick = Mock()
        runner.panel_policy.hidden = True
        runner.capture_started = 10.
        runner.native_size = old.size
        runner.live_capture = SimpleNamespace(latest=Mock(return_value=(fresh, 10.25)))
        runner.avoidance.current_view = view
        runner.avoidance.leader = Mock()
        runner.avoidance.leader.locate.return_value = plan.anchor
        runner.ensure_combat_screen = Mock()
        runner.warning_scanner = self.scanner()
        runner.warning_observed_at = 9.9
        return runner, old, fresh, view, plan

    def test_preplanning_and_dispatch_skip_duplicate_registration_and_reset_flags(self):
        r, old, fresh, view, plan = self.runner_scene()
        self.publish(r.warning_scanner, fresh, view, 10.25)
        r.fast_map_view = view
        r.fast_warning_mask = plan.danger
        with patch('legion.engine.time.monotonic', return_value=10.4), \
                patch('legion.defeat.defeat_screen', return_value=None), \
                patch('legion.steering.SceneryReference') as seed:
            self.assertIs(r.refresh_warning_frame(old), fresh)
            self.assertTrue(r.warning_refresh_exact_map)
            self.assertEqual(r.warning_observed_at, 9.9)
            np.testing.assert_array_equal(r.fast_warning_mask, plan.danger)
            self.assertFalse(r.fast_raw_warning.any())
            r.capture_started = 10.
            image, current = r.refresh_escape_plan(old, plan)
            self.assertIs(image, fresh)
            self.assertTrue(r.avoidance.diagnostic['steering_refresh_exact_map'])
            self.assertEqual(current.destination, plan.destination)
            r.avoidance.leader.locate.assert_called_once_with(fresh, r.avoidance.current_view, 10.25)
            seed.assert_not_called()
            r.live_capture.latest.assert_called_with(after=10., max_age=.25)
            self.assertEqual(r.exact_map_refresh_hits, {'preplanning': 1, 'dispatch': 1})
            r.fast_warning_mask = None
            r.refresh_warning_frame(fresh)
            self.assertFalse(r.warning_refresh_exact_map)
            r.capture_started = 10.3
            r.refresh_escape_plan(fresh, current)
            self.assertFalse(r.avoidance.diagnostic['steering_refresh_exact_map'])

    def test_publication_during_seed_build_is_used_before_seed_usability(self):
        for stage in ('preplanning', 'dispatch'):
            with self.subTest(stage=stage):
                r, old, fresh, view, plan = self.runner_scene()
                r.fast_map_view = view
                r.fast_warning_mask = plan.danger
                reference = Mock()
                reference.usable.return_value = False
                def build(*args, **kwargs):
                    self.publish(r.warning_scanner, fresh, view, 10.25)
                    return reference
                with patch('legion.engine.time.monotonic', return_value=10.4), \
                        patch('legion.defeat.defeat_screen', return_value=None), \
                        patch('legion.steering.SceneryReference', side_effect=build) as seed:
                    result = (r.refresh_warning_frame(old) if stage == 'preplanning'
                              else r.refresh_escape_plan(old, plan))
                self.assertIsNotNone(result)
                seed.assert_called_once()
                reference.usable.assert_not_called()
                reference.align.assert_not_called()
                self.assertEqual(r.exact_map_refresh_hits[stage], 1)

    def test_publication_during_alignment_is_rechecked_once_only_after_failure(self):
        for stage in ('preplanning', 'dispatch'):
            for flow_succeeds in (False, True):
                with self.subTest(stage=stage, flow_succeeds=flow_succeeds):
                    r, old, fresh, view, plan = self.runner_scene()
                    r.fast_map_view = view
                    r.fast_warning_mask = plan.danger
                    reference = Mock(failure='scenery-track-lost')
                    reference.usable.return_value = True
                    def align(*args):
                        self.publish(r.warning_scanner, fresh, view, 10.25)
                        return view if flow_succeeds else None
                    reference.align.side_effect = align
                    with patch('legion.engine.time.monotonic', return_value=10.4), \
                            patch('legion.defeat.defeat_screen', return_value=None), \
                            patch('legion.steering.SceneryReference', return_value=reference) as seed, \
                            patch.object(r.warning_scanner, 'exact_view', wraps=r.warning_scanner.exact_view) as exact:
                        result = (r.refresh_warning_frame(old) if stage == 'preplanning'
                                  else r.refresh_escape_plan(old, plan))
                    self.assertIs(result if stage == 'preplanning' else result[0], fresh)
                    self.assertEqual(r.capture_started, 10.25)
                    self.assertEqual(r.warning_observed_at, 9.9)
                    self.assertEqual(r.exact_map_refresh_hits[stage], int(not flow_succeeds))
                    # Dispatch first probes availability without consuming or
                    # counting the pose; preplanning has no preparation probe.
                    probe_count = int(stage == 'dispatch')
                    self.assertEqual(exact.call_count, (2 if flow_succeeds else 3) + probe_count)
                    reference.align.assert_called_once_with(fresh, 10.25, None)
                    seed.assert_called_once()
                    r.ensure_combat_screen.assert_called_once_with(fresh)
                    if stage == 'dispatch':
                        self.assertEqual(result[1].destination, plan.destination)
                        r.avoidance.leader.locate.assert_called_once()

    def test_failed_alignment_recheck_cannot_accept_missing_wrong_or_expired_publication(self):
        for stage in ('preplanning', 'dispatch'):
            for invalid in ('missing', 'clone', 'source', 'panel', 'generation', 'stopped', 'error', 'expired'):
                with self.subTest(stage=stage, invalid=invalid):
                    r, old, fresh, view, plan = self.runner_scene()
                    r.fast_map_view = view
                    r.fast_warning_mask = plan.danger
                    now = [10.4]
                    reference = Mock(failure='scenery-track-lost')
                    reference.usable.return_value = True
                    def align(*args):
                        if invalid == 'generation':
                            r.warning_scanner.set_panel((.1,.2,.3,.4))
                            r.warning_scanner.set_panel(None)
                        if invalid == 'panel':r.warning_scanner.set_panel((.1,.2,.3,.4))
                        if invalid != 'missing':
                            self.publish(r.warning_scanner, fresh.copy() if invalid == 'clone' else fresh,
                                         view, 10.2 if invalid == 'source' else 10.25)
                        if invalid == 'stopped':r.warning_scanner.stopped.set()
                        if invalid == 'error':r.warning_scanner.error = 'failed'
                        if invalid == 'expired':now[0] = 10.651
                        return None
                    reference.align.side_effect = align
                    with patch('legion.engine.time.monotonic', side_effect=lambda: now[0]), \
                            patch('legion.defeat.defeat_screen', return_value=None), \
                            patch('legion.steering.SceneryReference', return_value=reference) as seed, \
                            patch.object(r.warning_scanner, 'exact_view', wraps=r.warning_scanner.exact_view) as exact:
                        result = (r.refresh_warning_frame(old) if stage == 'preplanning'
                                  else r.refresh_escape_plan(old, plan))
                    self.assertIs(result, old if stage == 'preplanning' else None)
                    self.assertEqual(r.capture_started, 10.)
                    self.assertEqual(r.warning_observed_at, 9.9)
                    self.assertEqual(r.exact_map_refresh_hits[stage], 0)
                    probe_count = int(stage == 'dispatch')
                    self.assertEqual(exact.call_count, (2 if invalid == 'expired' else 3) + probe_count)
                    reference.align.assert_called_once()
                    seed.assert_called_once()
                    r.held_joystick.steer.assert_not_called()

    def test_wrong_pixels_time_panel_stopped_or_failed_scanner_keep_fallback(self):
        for invalid in ('clone', 'source', 'panel', 'stopped', 'error'):
            with self.subTest(invalid=invalid):
                r, old, fresh, view, plan = self.runner_scene()
                self.publish(r.warning_scanner, fresh.copy() if invalid == 'clone' else fresh,
                             view, 10.2 if invalid == 'source' else 10.25)
                if invalid == 'panel':r.panel_policy.hidden = False
                if invalid == 'stopped':r.warning_scanner.stopped.set()
                if invalid == 'error':r.warning_scanner.error = 'failed'
                with patch('legion.engine.time.monotonic', return_value=10.4), \
                        patch('legion.defeat.defeat_screen', return_value=None), \
                        patch('legion.steering.SceneryReference') as seed:
                    seed.return_value.usable.return_value = False
                    self.assertIsNone(r.refresh_escape_plan(old, plan))
                    seed.assert_called_once()
                self.assertEqual(r.exact_map_refresh_hits['dispatch'], 0)
                r.held_joystick.release.assert_called_once()
                r.held_joystick.steer.assert_not_called()

    def test_same_layout_new_generation_cannot_rebind_inflight_lookup(self):
        r, old, fresh, view, plan = self.runner_scene()
        reference = Mock()
        reference.usable.return_value = False
        def build(*args, **kwargs):
            r.warning_scanner.set_panel((.1, .2, .3, .4))
            r.warning_scanner.set_panel(None)
            self.publish(r.warning_scanner, fresh, view, 10.25)
            return reference
        with patch('legion.engine.time.monotonic', return_value=10.4), \
                patch('legion.defeat.defeat_screen', return_value=None), \
                patch('legion.steering.SceneryReference', side_effect=build):
            self.assertIsNone(r.refresh_escape_plan(old, plan))
        self.assertEqual(r.exact_map_refresh_hits['dispatch'], 0)
        reference.usable.assert_called_once()

    def test_exact_hit_still_checks_fresh_leader_target_and_formation(self):
        for invalid in ('leader', 'danger', 'terrain', 'follower'):
            with self.subTest(invalid=invalid):
                r, old, fresh, view, plan = self.runner_scene()
                if invalid == 'leader':r.avoidance.leader.locate.return_value = None
                if invalid == 'danger':plan = replace(plan, destination=plan.anchor)
                if invalid == 'terrain':view.walkable[489:512,489:512] = 0
                if invalid == 'follower':
                    plan = replace(plan, anchor=(500,550), destination=(500,450), automatic_target=True)
                    r.avoidance.leader.locate.return_value = plan.anchor
                    scenes.FormationRefreshTests.follower(fresh, (390,840))
                self.publish(r.warning_scanner, fresh, view, 10.25)
                with patch('legion.engine.time.monotonic', return_value=10.4), \
                        patch('legion.defeat.defeat_screen', return_value=None), \
                        patch('legion.steering.SceneryReference') as seed:
                    self.assertIsNone(r.refresh_escape_plan(old, plan))
                    seed.assert_not_called()
                self.assertEqual(r.exact_map_refresh_hits['dispatch'], 1)
                r.held_joystick.release.assert_called_once()
                r.held_joystick.steer.assert_not_called()

    def test_exact_hit_cannot_bypass_new_warning_expansion(self):
        r, old, fresh, view, plan = self.runner_scene()
        self.publish(r.warning_scanner, fresh, view, 10.25)
        mask = np.zeros_like(plan.danger)
        mask[495:505,495:505] = 255
        r.warning_scanner.memory.observe(mask, view, 10.2)
        with patch('legion.engine.time.monotonic', return_value=10.4), \
                patch('legion.defeat.defeat_screen', return_value=None):
            self.assertIsNone(r.refresh_escape_plan(old, plan))
        self.assertEqual(r.warning_scanner.last_confirmation(), 10.2)
        self.assertEqual(r.warning_observed_at, 9.9)

    def test_screen_guards_run_before_exact_map_reuse(self):
        for invalid in ('death', 'menu', 'layout', 'native_size'):
            with self.subTest(invalid=invalid):
                r, old, fresh, view, plan = self.runner_scene()
                self.publish(r.warning_scanner, fresh, view, 10.25)
                if invalid == 'menu':r.ensure_combat_screen.side_effect = RunError('menu')
                if invalid == 'layout':r.ensure_combat_screen.side_effect = lambda image:setattr(r.panel_policy, 'hidden', False)
                if invalid == 'native_size':r.live_capture.latest.return_value = (Image.new('RGB',(900,1600)),10.25)
                with patch('legion.engine.time.monotonic', return_value=10.4), \
                        patch('legion.defeat.defeat_screen', return_value='death' if invalid == 'death' else None):
                    if invalid in ('menu', 'native_size'):
                        with self.assertRaises((RunError, SetupError)):r.refresh_escape_plan(old, plan)
                    else:self.assertIsNone(r.refresh_escape_plan(old, plan))
                self.assertEqual(r.exact_map_refresh_hits['dispatch'], 0)
                r.held_joystick.release.assert_called_once()

    def test_custom_scanner_without_exact_handoff_is_optional(self):
        r, *_ = self.runner_scene()
        for scanner in (None, SimpleNamespace(panel_generation=0), Mock()):
            r.warning_scanner = scanner
            self.assertIsNone(r.refresh_map_provider('dispatch'))

    def test_real_dispatch_gains_time_without_extending_400ms_deadline(self):
        for timing in ('absent', 'before_seed', 'during_seed', 'late_publication', 'later_checks_slow',
                       'during_failed_align', 'expired_after_failed_align', 'slow_checks_after_failed_align'):
            with self.subTest(timing=timing):
                world = RetreatWorld(self)
                old = world.frame()
                old_view = world.observer.current_view
                fresh = world.frame()
                current_view = world.observer.current_view
                world.now = 10.5
                r = world.runner
                r.capture_started = 10.
                r.panel_policy.hidden = True
                r.fast_map_view = old_view
                r.live_capture = SimpleNamespace(latest=Mock(return_value=(fresh,10.3)))
                r.warning_scanner = self.scanner()
                r.warning_observed_at = 9.9
                world.observer.anchor_fraction = (.5,.53)
                world.observer.party_radius = 50
                def leader(*args):
                    if timing in ('later_checks_slow', 'slow_checks_after_failed_align'):world.now += .25
                    return world.anchor
                world.observer.leader = SimpleNamespace(locate=leader)
                reference = Mock()
                reference.usable.return_value = True
                def align(*args):
                    if timing in ('during_failed_align', 'expired_after_failed_align', 'slow_checks_after_failed_align'):
                        world.now += .15 if timing == 'expired_after_failed_align' else .06
                        self.publish(r.warning_scanner, fresh, current_view, 10.3)
                        return None
                    world.now += .15
                    return current_view
                reference.align.side_effect = align
                def build(*args, **kwargs):
                    world.now += .25 if timing == 'late_publication' else .08
                    if timing in ('during_seed', 'late_publication'):
                        self.publish(r.warning_scanner, fresh, current_view, 10.3)
                    return reference
                if timing in ('before_seed', 'later_checks_slow'):
                    self.publish(r.warning_scanner, fresh, current_view, 10.3)
                with patch('legion.engine.time.monotonic', side_effect=lambda:world.now), \
                        patch('legion.defeat.defeat_screen', return_value=None), \
                        patch('legion.steering.SceneryReference', side_effect=build) as seed:
                    result = r.observe_warning(old)
                self.assertEqual(result.state, 'candidate')
                self.assertEqual(r.capture_started, 10. if timing == 'expired_after_failed_align' else 10.3)
                self.assertEqual(r.warning_observed_at, 9.9)
                accepted = timing in ('before_seed', 'during_seed', 'during_failed_align')
                self.assertEqual(world.hold.active, accepted)
                self.assertEqual([a for _,a,*_ in world.touches], [0,2] if accepted else [])
                self.assertEqual(r.exact_map_refresh_hits['dispatch'], int(timing in
                    ('before_seed', 'during_seed', 'later_checks_slow', 'during_failed_align', 'slow_checks_after_failed_align')))
                if accepted:
                    self.assertLessEqual(r.first_warning_input_at-10.3, .4)
                    if timing == 'during_failed_align':reference.align.assert_called_once()
                    else:reference.align.assert_not_called()
                else:
                    self.assertGreater(world.now-10.3, .4)
                    self.assertIsNone(r.first_warning_input_at)
                self.assertEqual(seed.call_count, int(timing in
                    ('absent', 'during_seed', 'late_publication', 'during_failed_align',
                     'expired_after_failed_align', 'slow_checks_after_failed_align')))


if __name__ == '__main__':unittest.main()
