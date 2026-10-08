import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
from reaction_benchmark import evaluate
from replay_reactions import RecordedDevice
from legion.engine import Stopped


class ReplayGateTests(unittest.TestCase):
    def test_temporary_recording_gap_does_not_silently_end_replay(self):
        capture=SimpleNamespace(latest=Mock(side_effect=[None,('frame',1)]),done=Mock())
        capture.done.is_set.return_value=False
        with patch('replay_reactions.time.sleep'):
            self.assertEqual(RecordedDevice(capture).screenshot(),'frame')
        capture.done.is_set.return_value=True;capture.latest=Mock(return_value=None)
        with self.assertRaises(Stopped):RecordedDevice(capture).screenshot()

    def test_starved_recording_is_an_error_not_successful_completion(self):
        capture=SimpleNamespace(latest=Mock(return_value=None),done=Mock())
        capture.done.is_set.return_value=False
        with patch('replay_reactions.time.monotonic',side_effect=[0,0,3]),patch('replay_reactions.time.sleep'):
            with self.assertRaisesRegex(RuntimeError,'incomplete'):RecordedDevice(capture).screenshot()

    def result(self,*taps):
        return dict(clip_start=10,taps=[dict(seconds=t) for t in taps],
                    scanner=dict(error=None,checks_per_second=12),map_tracker=dict(error=None),guard_failures=[])

    def test_uses_video_onset_not_detector_time_and_conservative_interval(self):
        episode=[dict(onset=[11,11.1],end=14)]
        self.assertTrue(evaluate(self.result(1.4),episode)['passed'])
        row=evaluate(self.result(1.55),episode)
        self.assertFalse(row['passed'])
        self.assertEqual(row['episodes'][0]['delay_interval'],[.45,.55])

    def test_missing_episode_and_false_early_input_fail(self):
        episode=[dict(onset=[11,11.1],end=14)]
        self.assertFalse(evaluate(self.result(),episode)['passed'])
        self.assertFalse(evaluate(self.result(.5,1.4),episode)['passed'])
        self.assertFalse(evaluate(self.result(1.4),episode+[dict(onset=[16,16.1],end=19)])['passed'])

    def test_worker_failure_cannot_pass(self):
        result=self.result(1.4);result['scanner']['error']='capture failed'
        self.assertFalse(evaluate(result,[dict(onset=[11,11.1],end=14)])['passed'])

    def test_bounded_follow_through_requires_an_actual_in_episode_input(self):
        episodes=[dict(onset=[11,11.1],end=14,follow_through=1.3)]
        row=evaluate(self.result(1.4,4.4),episodes)
        self.assertTrue(row['passed']);self.assertEqual(row['follow_through_inputs'],[14.4])
        self.assertFalse(evaluate(self.result(4.4),episodes)['passed'])
        self.assertFalse(evaluate(self.result(1.4,5.4),episodes)['passed'])

    def test_return_to_fight_is_reported_separately_and_cannot_satisfy_a_warning(self):
        result=self.result()
        result['inputs']=[dict(seconds=1.2,purpose='fight'),dict(seconds=1.4,purpose='escape'),
                          dict(seconds=4.5,purpose='fight')]
        episodes=[dict(onset=[11,11.1],end=14)]
        report=evaluate(result,episodes)
        self.assertTrue(report['passed'])
        self.assertEqual(report['episodes'][0]['first_input'],11.4)
        self.assertEqual(report['return_to_fight_inputs'],[11.2,14.5])
        result['inputs']=[dict(seconds=1.2,purpose='fight')]
        self.assertFalse(evaluate(result,episodes)['passed'])

    def test_dispatch_after_video_ends_is_reported_as_unscorable(self):
        result=self.result(1.4,4.05);result['clip_end']=14
        row=evaluate(result,[dict(onset=[11,11.1],end=14)])
        self.assertTrue(row['passed']);self.assertEqual(row['unscorable_after_video'],[14.05])
