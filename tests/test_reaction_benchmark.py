import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
from PIL import Image
from reaction_benchmark import evaluate
from replay_reactions import RecordedDevice,ReplayCapture
from legion.engine import Stopped


class ReplayGateTests(unittest.TestCase):
    def test_prepared_prefetch_stops_even_when_its_bounded_queue_is_full(self):
        import io,queue,threading,zlib
        capture=ReplayCapture('unused.mp4',(0,0,1,1),0,1)
        packed=zlib.compress(bytes([255,0,0])*2)
        capture.spool=io.BytesIO(packed)
        capture.prepared=[(i*.05,0,len(packed),(1,1),(1,1)) for i in range(10)]
        capture.prefetched=queue.Queue(maxsize=3)
        capture.prefetch_ready=threading.Event();capture.prefetch_done=threading.Event()
        capture.prefetch_thread=threading.Thread(target=capture._prefetch_prepared)
        capture.prefetch_thread.start()
        self.assertTrue(capture.prefetch_ready.wait(1))
        self.assertEqual(capture.prefetched.qsize(),3)
        capture.close()
        self.assertFalse(capture.prefetch_thread.is_alive());self.assertTrue(capture.spool.closed)

    def test_corrupt_prepared_pixels_report_failure_not_an_empty_success(self):
        import io
        capture=ReplayCapture('unused.mp4',(0,0,1,1),0,1)
        capture.spool=io.BytesIO(b'broken')
        capture.prepared=[(0,0,6,(1,1),(1,1))]
        try:
            capture.play()
            self.assertTrue(capture.error);self.assertIsNone(capture.frame)
            self.assertEqual(capture.stats()['published'],0)
        finally:capture.close()

    def test_prepared_native_feed_keeps_source_timestamp_and_exact_pixels(self):
        from legion.vision import normalized
        frame=SimpleNamespace(time=0.,to_image=Mock(return_value=Image.new('RGB',(78,139),'red')))
        codec=SimpleNamespace(thread_count=0)
        container=Mock();container.__enter__=Mock(return_value=container);container.__exit__=Mock(return_value=False)
        container.streams=SimpleNamespace(video=[SimpleNamespace(codec_context=codec)])
        container.decode.return_value=iter([frame])
        capture=ReplayCapture('unused.mp4',(0,0,78,139),0,1,source_delay=.18,native_size=(900,1600))
        with patch('replay_reactions.av.open',return_value=container):capture.prepare()
        now=[20.]
        def wait(delay):now[0]+=delay;return False
        try:
            with patch('replay_reactions.time.monotonic',side_effect=lambda:now[0]),patch.object(capture.stopped,'wait',side_effect=wait):
                capture.play()
            self.assertIsNone(capture.error);self.assertEqual(capture.frame[1],20.)
            self.assertEqual(capture.frame[0].size,(900,1600))
            self.assertEqual(normalized(capture.frame[0]).size,(780,1387))
            self.assertEqual(normalized(capture.frame[0]).getpixel((0,0)),(255,0,0))
            self.assertAlmostEqual(capture.stats()['p95_delivery_age'],.18)
        finally:capture.close()
        self.assertTrue(capture.spool.closed)


    def test_finished_replay_releases_runner_without_waiting_for_cyclic_gc(self):
        import gc,weakref,tempfile
        from pathlib import Path
        import replay_reactions as module
        refs=[]
        class Runner:
            def __init__(self,*a):
                self.avoidance=SimpleNamespace(navigator=None)
                refs.append(weakref.ref(self))
        capture=SimpleNamespace(thread=SimpleNamespace(start=lambda:None),ready=SimpleNamespace(wait=lambda t:True),
            done=SimpleNamespace(is_set=lambda:True),error=None,started=0.,close=lambda:None,stats=lambda:{})
        scanner=SimpleNamespace(close=lambda:None,stats=lambda:{},events=lambda:[])
        tracker=SimpleNamespace(close=lambda:None,stats=lambda:{})
        enabled=gc.isenabled();gc.disable()
        try:
            with tempfile.TemporaryDirectory() as folder,patch.object(module,'Runner',Runner), \
                patch.object(module,'ReplayCapture',return_value=capture), \
                patch.object(module,'PositionController',return_value=SimpleNamespace()), \
                patch.object(module,'FastWarningScanner',return_value=scanner), \
                patch.object(module,'MapTracker',return_value=tracker),patch('builtins.print'):
                module.replay(Path('unused.mp4'),(0,0,780,1387),0,1,Path(folder),False)
            self.assertEqual(len(refs),1)
            self.assertIsNone(refs[0]())
        finally:
            if enabled:gc.enable()

    def test_overdue_video_skips_conversion_without_changing_source_timestamps(self):
        now=[20.]
        frames=[SimpleNamespace(time=t,to_image=Mock(return_value=Image.new('RGB',(780,1387))))
                for t in (0,.033,.067,.1)]
        def decode(**kwargs):
            yield frames[0]
            now[0]=20.1
            yield from frames[1:]
        codec=SimpleNamespace(thread_count=0)
        container=Mock();container.__enter__=Mock(return_value=container);container.__exit__=Mock(return_value=False)
        container.streams=SimpleNamespace(video=[SimpleNamespace(codec_context=codec)])
        container.decode=decode
        capture=ReplayCapture('unused.mp4',(0,0,780,1387),0,1)
        with patch('replay_reactions.av.open',return_value=container), \
                patch('replay_reactions.time.monotonic',side_effect=lambda:now[0]):
            capture.play()
        self.assertIsNone(capture.error)
        self.assertEqual(codec.thread_count,1)
        self.assertEqual(capture.stats()['skipped_late'],2)
        self.assertEqual(capture.stats()['published'],2)
        frames[1].to_image.assert_not_called();frames[2].to_image.assert_not_called()
        self.assertEqual(capture.frame[1],20.1)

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
