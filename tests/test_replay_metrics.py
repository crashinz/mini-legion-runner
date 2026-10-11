from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import replay_reactions as replay_module
from replay_reactions import RecordedDevice,attribute_movement_dispatches,directional_intervals
from legion.held_joystick import HeldJoystick


class ReplayMetricsTests(unittest.TestCase):
    def test_centered_wait_and_releases_do_not_count_as_movement(self):
        events=[dict(kind='joystick_contact',seconds=t,action=a,x=x,y=100)
                for t,a,x in [(0,0,100),(.1,2,170),(.4,2,165),(.8,2,100),
                              (2,2,100),(3,2,30),(3.4,1,30),(4,0,100),(4.1,1,100)]]
        self.assertEqual(directional_intervals(events),[(.1,.8),(3,3.4)])

    def test_tap_and_swipe_keep_the_accepted_plan_purpose_at_dispatch(self):
        device=RecordedDevice(SimpleNamespace(started=0.))
        class Dodge:
            def points(self,image,plan,*args,**kwargs):return [(10,20)]
        class Runner:
            dodging=Dodge()
            def observe_warning(self,plan):
                device.tap(1,2)  # An observation can touch UI before a movement plan.
                self.dodging.points(None,plan,0.,0.)
                device.tap(10,20)
                device.swipe(10,20,40,20,100)
                plan.purpose='escape'  # Later planning must not rewrite the actions.
        runner=Runner();restore=attribute_movement_dispatches(runner,device)
        try:
            with patch('replay_reactions.time.sleep'):
                runner.observe_warning(SimpleNamespace(purpose='fight'))
            device.tap(3,4)
            self.assertEqual([row.get('purpose') for row in device.inputs],[None,'fight','fight',None])
            self.assertIs(device.taps[1],device.inputs[1])
            self.assertIs(device.swipes[0],device.inputs[2])
        finally:restore()
        self.assertNotIn('observe_warning',vars(runner))
        self.assertNotIn('points',vars(runner.dodging))

    def test_rejected_or_interrupted_plan_does_not_leak_into_later_dispatch(self):
        device=RecordedDevice(SimpleNamespace(started=0.))
        runner=SimpleNamespace(dodging=SimpleNamespace(points=lambda image,plan: plan.points))
        def observe(plan):
            runner.dodging.points(None,plan)
            if plan.interrupt:raise RuntimeError('guarded before dispatch')
            device.tap(10,20)
        runner.observe_warning=observe
        original_points=runner.dodging.points
        restore=attribute_movement_dispatches(runner,device)
        try:
            with self.assertRaisesRegex(RuntimeError,'guarded'):
                runner.observe_warning(SimpleNamespace(purpose='escape',points=[(10,20)],interrupt=True))
            device.tap(1,2)
            runner.observe_warning(SimpleNamespace(purpose='fight',points=[],interrupt=False))
            self.assertEqual([row.get('purpose') for row in device.inputs],[None,None])
        finally:restore()
        self.assertIs(runner.observe_warning,observe)
        self.assertIs(runner.dodging.points,original_points)

    def test_watchdog_release_during_diagnostics_cannot_steal_move_attribution(self):
        now=[100.1]
        capture=SimpleNamespace(started=100.,stopped=threading.Event(),done=threading.Event(),
            thread=SimpleNamespace(start=lambda:None),ready=SimpleNamespace(wait=lambda timeout:True),
            error=None,close=lambda:None,stats=lambda:{})
        class Runner:
            def __init__(self,device,cfg,control,log):
                self.control=control
                self.avoidance=SimpleNamespace(navigator=None,diagnostic={})
                self.dodging=SimpleNamespace(points=lambda *args,**kwargs:[(170,100)])
                self.capture_started=100.;self.warning_observed_at=100.
                self.last_input_kind='joystick';self.first_warning_input_at=100.1
            def screen(self):return None
            def observe_warning(self,image):
                plan=SimpleNamespace(purpose='fight',state='candidate',reason='saved fight position',destination=(170,100))
                self.dodging.points(image,plan,now[0],100.)
                self.held_joystick.steer((100,100),(170,100),100.,plan.purpose)
                self.record_warning(image,plan,0.,1)
            def record_warning(self,*args):
                now[0]=100.8
                self.held_joystick.tick()  # The real watchdog expires before recording finishes.
            def wait_combat_frame(self):capture.done.set()
        scanner=SimpleNamespace(close=lambda:None,stats=lambda:{},events=lambda:[])
        tracker=SimpleNamespace(close=lambda:None,stats=lambda:{})
        with tempfile.TemporaryDirectory() as folder,patch.object(replay_module,'Runner',Runner), \
                patch.object(replay_module,'ReplayCapture',return_value=capture), \
                patch.object(replay_module,'PositionController',return_value=SimpleNamespace()), \
                patch.object(replay_module,'FastWarningScanner',return_value=scanner), \
                patch.object(replay_module,'MapTracker',return_value=tracker), \
                patch('legion.diagnostics.FightDiagnostics',return_value=SimpleNamespace(close=lambda:None)), \
                patch('legion.held_joystick.HeldJoystick',side_effect=lambda c,control:HeldJoystick(c,control,clock=lambda:now[0],start_worker=False)), \
                patch('replay_reactions.time.monotonic',side_effect=lambda:now[0]),patch('builtins.print'):
            result=replay_module.replay(Path('unused.mp4'),(0,0,780,1387),0,1,Path(folder),False,
                                        direct_hold=True,live_diagnostics=True)
        self.assertEqual([row['action'] for row in result['inputs']],[0,2,1])
        self.assertEqual([row.get('purpose') for row in result['inputs']],['fight','fight','fight'])
        self.assertEqual(len(result['directional_intervals']),1)
        self.assertAlmostEqual(result['directional_intervals'][0][0],.1)
        self.assertAlmostEqual(result['directional_intervals'][0][1],.8)
