import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import test_steering as scenes
from legion.steering import prepare_escape_reference, refresh_escape


class DispatchPreparationTests(unittest.TestCase):
    def test_prepared_seed_preserves_camera_and_formation_checks(self):
        case=scenes.SteeringTests()
        old,view,plan=case.scene()
        fresh=old.copy()
        leader=Mock();leader.locate.return_value=plan.anchor
        prepared=prepare_escape_reference(old,view,10,None)
        with patch('legion.steering.SceneryReference',side_effect=AssertionError('rebuilt old seed')):
            result,current=refresh_escape(old,plan,view,10,fresh,10.2,None,
                                          leader,(.5,.53),prepared_reference=prepared)
        self.assertEqual(result.destination,plan.destination)
        self.assertTrue(result.leader_verified)
        leader.locate.assert_called_once_with(fresh,current,10.2)
        leader.locate.return_value=None
        self.assertIsNone(refresh_escape(old,plan,view,10,fresh,10.2,None,
                                         leader,(.5,.53),prepared_reference=prepared))
        self.assertIsNone(refresh_escape(old,plan,view,10,fresh,10.501,None,
                                         leader,(.5,.53),prepared_reference=prepared))

    def test_preparation_is_bound_to_exact_old_frame_view_clock_and_panel(self):
        old,view,plan=scenes.SteeringTests().scene()
        prepared=prepare_escape_reference(old,view,10,None)
        self.assertTrue(prepared.matches(old,view,10,None))
        for image,current,at,panel in ((old.copy(),view,10,None),
                (old,replace(view),10,None),(old,view,10.01,None),
                (old,view,10,(0,.5,.4,.7))):
            with self.subTest(at=at,panel=panel):
                self.assertFalse(prepared.matches(image,current,at,panel))
        leader=Mock();leader.locate.return_value=plan.anchor
        fresh=old.copy()
        with patch('legion.steering.SceneryReference',wraps=type(prepared.reference)) as constructor:
            self.assertIsNotNone(refresh_escape(old,plan,view,10.01,fresh,10.2,None,
                leader,(.5,.53),prepared_reference=prepared))
        constructor.assert_called_once_with(old,view,10.01,None,reuse_points=True)

    def runner(self):
        case=scenes.RunnerSteeringTests();case.setUp()
        return case.runner,case.old,case.fresh,case.plan

    def test_selects_new_pixels_after_preparing_old_seed_and_checks_those_pixels(self):
        r,old,first,plan=self.runner();newest=first.copy();events=[]
        def latest(**kwargs):
            events.append(('capture',kwargs['after']))
            return (first,10.2) if len(events)==1 else (newest,10.3)
        r.live_capture.latest.side_effect=latest
        original=prepare_escape_reference
        def prepare(*args):
            events.append(('prepare',args[2]));return original(*args)
        with patch('legion.engine.time.monotonic',return_value=10.4), \
                patch('legion.steering.prepare_escape_reference',side_effect=prepare), \
                patch('legion.defeat.defeat_screen',return_value=False) as defeat:
            image,refreshed=r.refresh_escape_plan(old,plan)
        self.assertEqual(events,[('capture',10.),('prepare',10.),('capture',10.2)])
        self.assertIs(image,newest);self.assertEqual(r.capture_started,10.3)
        defeat.assert_called_once_with(newest)
        r.ensure_combat_screen.assert_called_once_with(newest)
        r.avoidance.leader.locate.assert_called_once()
        self.assertIs(r.avoidance.leader.locate.call_args.args[0],newest)
        r.held_joystick.steer.assert_not_called()

    def test_reselection_does_not_extend_old_frame_gap_or_relabel_a_clock(self):
        r,old,first,plan=self.runner()
        r.live_capture.latest.side_effect=[(first,10.2),(first.copy(),10.51)]
        with patch('legion.engine.time.monotonic',return_value=10.4):
            self.assertIsNone(r.refresh_escape_plan(old,plan))
        self.assertEqual(r.capture_started,10.)
        r.held_joystick.release.assert_called_once()
        r.held_joystick.steer.assert_not_called()

    def test_exact_accepted_frame_skips_old_seed_work_and_reselection(self):
        r,old,fresh,plan=self.runner()
        r.refresh_map_provider=Mock(return_value=Mock(return_value=r.avoidance.current_view))
        with patch('legion.engine.time.monotonic',return_value=10.4), \
                patch('legion.defeat.defeat_screen',return_value=False), \
                patch('legion.steering.prepare_escape_reference',side_effect=AssertionError('unneeded seed')):
            image,_=r.refresh_escape_plan(old,plan)
        self.assertIs(image,fresh)
        r.live_capture.latest.assert_called_once_with(after=10.,max_age=.25)

    def test_death_arriving_during_preparation_is_checked_on_final_pixels(self):
        r,old,first,plan=self.runner();dead=first.copy();clock=[10.4]
        original=prepare_escape_reference
        def prepare(*args):
            clock[0]+=.08
            return original(*args)
        r.live_capture.latest.side_effect=[(first,10.2),(dead,10.3)]
        with patch('legion.engine.time.monotonic',side_effect=lambda:clock[0]), \
                patch('legion.steering.prepare_escape_reference',side_effect=prepare), \
                patch('legion.defeat.defeat_screen',side_effect=lambda image:image is dead):
            self.assertIsNone(r.refresh_escape_plan(old,plan))
        self.assertEqual(r.capture_started,10.)
        r.avoidance.leader.locate.assert_not_called()
        r.ensure_combat_screen.assert_not_called()
        r.held_joystick.release.assert_called_once()
        r.held_joystick.steer.assert_not_called()

    def test_exact_probe_is_not_counted_as_consumed_pose(self):
        r,old,fresh,plan=self.runner()
        from types import SimpleNamespace
        view=r.avoidance.current_view
        r.warning_scanner=SimpleNamespace(panel_generation=0,
            exact_view=Mock(return_value=view),evidence=Mock(return_value=(None,None)))
        with patch('legion.engine.time.monotonic',return_value=10.4), \
                patch('legion.defeat.defeat_screen',return_value=False):
            r.refresh_escape_plan(old,plan)
        self.assertEqual(r.exact_map_refresh_hits['dispatch'],1)
        self.assertTrue(r.avoidance.diagnostic['steering_refresh_exact_map'])
        # A positive availability probe before a death guard is not reuse.
        r.capture_started=10.;r.exact_map_refresh_hits['dispatch']=0
        with patch('legion.engine.time.monotonic',return_value=10.4), \
                patch('legion.defeat.defeat_screen',return_value=True):
            self.assertIsNone(r.refresh_escape_plan(old,plan))
        self.assertEqual(r.exact_map_refresh_hits['dispatch'],0)
        self.assertFalse(r.avoidance.diagnostic['steering_refresh_exact_map'])


if __name__=='__main__':unittest.main()
