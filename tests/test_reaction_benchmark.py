import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch
from PIL import Image
from reaction_benchmark import benchmark,evaluate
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
        self.assertTrue(row['limitations']);self.assertIn('within the supplied footage',row['scope'])

    def test_post_clip_input_cannot_satisfy_missing_or_late_in_clip_reaction(self):
        episode=[dict(onset=[11,11.1],end=14)]
        for taps,first in [((4.05,),None),((1.7,4.05),11.7)]:
            with self.subTest(taps=taps):
                result=self.result(*taps);result['clip_end']=14
                row=evaluate(result,episode)
                self.assertFalse(row['passed']);self.assertEqual(row['episodes'][0]['first_input'],first)
                self.assertEqual(row['unscorable_after_video'],[14.05])

    def contacts(self,*events,clip_end=16):
        result=self.result();result['clip_end']=clip_end
        result['inputs']=[dict(seconds=at,kind='joystick_contact',action=action,x=x,y=100,purpose=purpose)
                          for at,action,x,purpose in events]
        return result

    def test_centered_contact_cannot_satisfy_a_warning(self):
        result=self.contacts((1.1,0,100,'escape'),(1.2,2,100,'escape'),(1.3,1,100,'escape'))
        row=evaluate(result,[dict(onset=[11,11.1],end=14)])
        self.assertFalse(row['passed']);self.assertIsNone(row['episodes'][0]['first_input'])
        self.assertEqual(row['directional_intervals'],[])
        self.assertTrue(evaluate(result,[])['passed'])  # A quiet clip permits centred waiting.

    def test_first_reaction_is_off_center_move_not_contact_down(self):
        result=self.contacts((1.1,0,100,None),(1.4,2,160,'escape'),(1.8,2,100,'wait'),(2,1,100,None))
        row=evaluate(result,[dict(onset=[11,11.1],end=14)])
        self.assertTrue(row['passed']);self.assertEqual(row['episodes'][0]['first_input'],11.4)
        self.assertEqual(row['directional_intervals'],[(11.4,11.8)])

    def test_directional_contact_requires_an_origin_and_eventual_release(self):
        for events in [((1.2,2,160,'escape'),(2,1,160,None)),
                       ((1.1,0,100,None),(1.2,2,160,'escape'))]:
            with self.subTest(events=events):
                row=evaluate(self.contacts(*events),[dict(onset=[11,11.1],end=16)])
                self.assertFalse(row['passed']);self.assertIn('inputs',row['errors'])

    def test_sustained_escape_outside_warning_window_fails(self):
        result=self.contacts((1.1,0,100,None),(1.2,2,160,'escape'),(5,1,160,None))
        row=evaluate(result,[dict(onset=[11,11.1],end=14)])
        self.assertFalse(row['passed'])
        self.assertEqual(row['unexpected_inputs'],[])
        self.assertEqual(row['unexpected_directional_intervals'],[(14,15)])
        self.assertTrue(evaluate(result,[dict(onset=[11,11.1],end=14,follow_through=1)])['passed'])

    def test_continuous_motion_does_not_hide_a_gap_between_warning_windows(self):
        result=self.contacts((1.1,0,100,None),(1.2,2,160,'escape'),(5,1,160,None))
        row=evaluate(result,[dict(onset=[11,11.1],end=12),dict(onset=[14,14.1],end=15)])
        self.assertFalse(row['passed']);self.assertEqual(row['unexpected_directional_intervals'],[(12,14)])
        self.assertIsNone(row['episodes'][1]['first_input'])

    def test_held_return_to_fight_is_separate_from_escape(self):
        result=self.contacts((1.1,0,100,None),(1.4,2,160,'escape'),(2,2,40,'fight'),(5,1,40,None))
        row=evaluate(result,[dict(onset=[11,11.1],end=12)])
        self.assertTrue(row['passed']);self.assertEqual(row['directional_intervals'],[(11.4,12)])
        self.assertEqual(row['return_to_fight_inputs'],[12])
        result=self.contacts((1.1,0,100,None),(1.4,2,160,'fight'),(2,1,160,None))
        self.assertFalse(evaluate(result,[dict(onset=[11,11.1],end=12)])['passed'])

    def test_release_cleanup_after_video_is_not_a_new_movement(self):
        result=self.contacts((1.1,0,100,None),(1.4,2,160,'escape'),(4.1,1,160,None),clip_end=14)
        row=evaluate(result,[dict(onset=[11,11.1],end=14)])
        self.assertTrue(row['passed']);self.assertEqual(row['directional_intervals'],[(11.4,14)])
        self.assertEqual(row['unscorable_after_video'],[])
        result['inputs'].insert(-1,dict(seconds=4.05,kind='joystick_contact',action=2,x=40,y=100,purpose='escape'))
        row=evaluate(result,[dict(onset=[11,11.1],end=14)])
        self.assertTrue(row['passed']);self.assertEqual(row['unscorable_after_video'],[14.05])
        self.assertTrue(row['limitations'])

    def test_post_clip_directional_contact_cannot_satisfy_missing_reaction(self):
        result=self.contacts((4.01,0,100,None),(4.03,2,160,'escape'),(4.1,1,160,None),clip_end=14)
        row=evaluate(result,[dict(onset=[13.6,13.65],end=14)])
        self.assertFalse(row['passed']);self.assertIsNone(row['episodes'][0]['first_input'])
        self.assertEqual(row['directional_intervals'],[])
        self.assertEqual(len(row['unscorable_after_video']),1)
        self.assertAlmostEqual(row['unscorable_after_video'][0],14.03)

    def test_contact_crossing_eof_still_fails_for_in_clip_quiet_window_movement(self):
        result=self.contacts((1.1,0,100,None),(1.4,2,160,'escape'),(4.03,2,40,'escape'),
                             (4.1,1,40,None),clip_end=14)
        row=evaluate(result,[dict(onset=[11,11.1],end=13)])
        self.assertFalse(row['passed']);self.assertEqual(row['unexpected_directional_intervals'],[(13,14)])
        self.assertEqual(len(row['unscorable_after_video']),1)
        self.assertAlmostEqual(row['unscorable_after_video'][0],14.03)

    def test_swipe_must_be_directional_and_its_whole_duration_is_scored(self):
        result=self.result()
        result['inputs']=[dict(seconds=1.4,kind='joystick',x1=100,y1=100,x2=160,y2=100,duration=300,purpose='escape')]
        episode=[dict(onset=[11,11.1],end=14)]
        row=evaluate(result,episode)
        self.assertTrue(row['passed']);self.assertEqual(len(row['directional_intervals']),1)
        self.assertAlmostEqual(row['directional_intervals'][0][0],11.4)
        self.assertAlmostEqual(row['directional_intervals'][0][1],11.7)
        result['inputs'][0]['duration']=4000
        row=evaluate(result,episode)
        self.assertFalse(row['passed']);self.assertEqual(row['unexpected_directional_intervals'],[(14,15.4)])
        result['inputs'][0].update(x2=100,duration=300)
        self.assertFalse(evaluate(result,episode)['passed'])

    def test_swipe_running_past_video_cannot_be_reported_as_fully_scorable(self):
        result=self.result();result['clip_end']=12
        result['inputs']=[dict(seconds=1.4,kind='joystick',x1=100,y1=100,x2=160,y2=100,duration=1000)]
        row=evaluate(result,[dict(onset=[11,11.1],end=12)])
        self.assertTrue(row['passed']);self.assertEqual(row['unscorable_after_video'],[12.4])
        self.assertEqual(row['directional_intervals'],[(11.4,12)])
        self.assertTrue(row['limitations'])

    def test_guard_failure_blocks_an_otherwise_timely_reaction(self):
        result=self.result(1.4);result['guard_failures']=[dict(seconds=1.5,reason='Wrong dungeon')]
        row=evaluate(result,[dict(onset=[11,11.1],end=14)])
        self.assertFalse(row['passed']);self.assertEqual(row['guard_failures'],1)

    def test_recording_feed_must_prove_complete_coverage_even_for_quiet_clip(self):
        result=self.result();result['clip_end']=14
        result['recording_feed']=dict(published=120,completed=True,source_coverage_complete=True,error=None)
        self.assertTrue(evaluate(result,[])['passed'])
        for field,value in [('error','decode failed'),('published',0),('completed',False),('source_coverage_complete',False)]:
            with self.subTest(field=field):
                changed=dict(result,recording_feed=dict(result['recording_feed'],**{field:value}))
                self.assertFalse(evaluate(changed,[])['passed'])
        result['recording_feed'].pop('completed')
        self.assertFalse(evaluate(result,[])['passed'])

    def test_no_observations_or_early_stop_cannot_pass_a_quiet_clip(self):
        for changed in [dict(checks=[]),dict(completed=False),dict(scanner=dict(frames=0,checks_per_second=0))]:
            with self.subTest(changed=changed):
                self.assertFalse(evaluate(dict(self.result(),**changed),[])['passed'])

    def test_benchmark_rejects_empty_unknown_and_duplicate_cases_before_running(self):
        from pathlib import Path
        for cases in [[],['missing'],['Sareal','missing'],['Sareal','Sareal']]:
            with self.subTest(cases=cases),patch('reaction_benchmark.replay') as replay:
                output=Mock()
                with self.assertRaises(ValueError):benchmark(Path('unused'),output,cases=cases)
                replay.assert_not_called();output.mkdir.assert_not_called()

    def test_benchmark_rejects_invalid_repeat_counts_before_running(self):
        from pathlib import Path
        for repeats in [0,-1,True,1.5,'2']:
            with self.subTest(repeats=repeats),patch('reaction_benchmark.replay') as replay:
                output=Mock()
                with self.assertRaises(ValueError):benchmark(Path('unused'),output,repeats=repeats)
                replay.assert_not_called();output.mkdir.assert_not_called()

    def test_benchmark_runs_every_requested_repeat_and_keeps_a_failed_trial(self):
        import json,tempfile
        from pathlib import Path
        case=dict(file='unused.mp4',crop=[0,0,1,1],start=10,end=14,episodes=[dict(onset=[11,11.1],end=14)])
        with tempfile.TemporaryDirectory() as directory,patch('reaction_benchmark.CASES',{'example':case}), \
                patch('reaction_benchmark.replay',side_effect=[self.result(1.4),self.result()]) as replay,patch('builtins.print'):
            output=Path(directory)/'results'
            report=benchmark(Path('unused'),output,repeats=2,cases=['example'])
            self.assertEqual(replay.call_count,2);self.assertEqual(len(report['trials']),2)
            self.assertFalse(report['passed']);self.assertTrue(report['trials'][0]['passed'])
            self.assertFalse(report['trials'][1]['passed'])
            self.assertFalse(json.loads((output/'summary.json').read_text())['passed'])
