import struct
import json
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock,patch
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from legion.fishing import Aim,BounceAim,Gauge,Policy,Screen,Vision,FishingRunner,reflected
from legion.capture import FastCapture,InputNotReady
from legion.adb import DeviceError
from legion.session import Session

FIXTURES=Path(__file__).parent/'fixtures'/'fishing'


class FishingTests(unittest.TestCase):
    def test_live_s_trace_keeps_middle_opportunities_away_from_turns(self):
        rows=json.loads((FIXTURES/'live-s-timing.json').read_text());aim=Aim();hits=[]
        for i,row in enumerate(rows):
            if row['fish'] is None:aim=Aim();continue
            g=Gauge(row['fish'],row['green'],row['height'],row['top'],row['bottom'],(620,1030))
            if not aim.ready(g,row['stamp'],row['t']):continue
            arrival=row['t']+.025
            j=next(j for j in range(i+1,len(rows)) if rows[j]['stamp']>=arrival)
            before,after=rows[j-1],rows[j]
            # Interpolate between the frames bracketing arrival; the next frame
            # alone can be another 77ms later on this saved direct-video trace.
            self.assertLess(after['stamp']-before['stamp'],.08)
            fraction=(arrival-before['stamp'])/(after['stamp']-before['stamp'])
            error=(before['fish']-before['green'])*(1-fraction)+(after['fish']-after['green'])*fraction
            self.assertLess(abs(error),g.height*.25)
            hits.append(row['stamp'])
        # Observed turns replace speculative bounces; a later safe opening is
        # preferable to guessing a reversal before the video shows it.
        self.assertGreaterEqual(len(hits),3);self.assertLess(hits[0],15)

    def test_learned_motion_rejects_overlap_at_turn_but_accepts_middle(self):
        # These two motions have an accurate multi-turn fit. Both intersect at
        # input arrival, but the first intersects at the uncertain reversal.
        for phase,expected in ((734.5,False),(635.5,True)):
            bounce=BounceAim()
            for t in np.arange(-2.4,.001,1/30):
                fish=reflected(phase+396*t,586,784)
                green=reflected(685+(phase-685)*332/396+332*t,602,768)
                gauge=Gauge(float(fish),float(green),60,560,810,(620,1030))
                bounce.observe(gauge,float(t))
            self.assertEqual(bounce.ready(gauge,0,.1,.025),expected)

    def test_failed_popup_is_recognized_without_generic_confirm_clicking(self):
        image=Image.open(FIXTURES/'failed.png').convert('RGB');vision=Vision()
        observed=vision.observe(image)
        self.assertIsNotNone(observed.failure);self.assertIsNone(observed.reward)
        self.assertIsNone(observed.gauge)
        self.assertIsNone(vision.observe(Image.fromarray((np.asarray(image)*.5).astype(np.uint8))).failure)
        # A Confirm button alone is not permission to dismiss an unknown prompt.
        rgb=np.asarray(image).copy();rgb[637:672,285:501]=220
        self.assertIsNone(vision.observe(Image.fromarray(rgb)).failure)

    def test_failure_counts_once_waits_and_obeys_attempt_limit(self):
        p=Policy(1);p.sent('pull',0);failure=Screen(failure=(390,770))
        self.assertIsNone(p.next(failure,1));self.assertEqual(p.failures,1)
        for t in (2,5.999):self.assertIsNone(p.next(failure,t))
        self.assertEqual(p.next(failure,6)[0],'confirm');p.sent('confirm',6)
        self.assertIsNone(p.next(failure,6.5))
        self.assertEqual(p.next(failure,8)[0],'confirm');p.sent('confirm',8)
        self.assertIsNone(p.next(Screen(start=(390,970),free=True,raid_off=True),9))
        self.assertTrue(p.done);self.assertEqual((p.pulls,p.catches,p.failures),(1,0,1))

    def test_failure_continues_only_with_attempts_and_bait_permission(self):
        for limit,bait,free,finish,expected in ((2,False,True,False,'start'),
                (0,False,False,False,None),(0,True,False,False,'start'),
                (0,True,True,True,None)):
            p=Policy(limit,bait);p.sent('pull',0)
            p.next(Screen(failure=(390,770)),1)
            p.next(Screen(failure=(390,770)),6);p.sent('confirm',6)
            result=p.next(Screen(start=(390,970),free=free,raid_off=True),7,finish=finish)
            self.assertEqual(result[0] if result else None,expected)
            self.assertEqual(p.catches,0);self.assertEqual(p.failures,1)
        p=Policy(1);p.next(Screen(failure=(390,770)),0)
        self.assertEqual(p.next(Screen(failure=(390,770)),5)[0],'confirm')
        self.assertEqual((p.pulls,p.catches,p.failures),(0,0,0))

    def test_s_pond_dark_scenery_does_not_extend_gauge_borders(self):
        vision=Vision();gauges=[]
        with np.load(FIXTURES/'s-live.npz') as data:
            for crop in np.cumsum(data['delta'],axis=0,dtype=np.uint8):
                rgb=np.zeros((int(data['height']),780,3),np.uint8)
                rgb[540:850,420:515]=crop;rgb[940:1120,550:710]=data['pull']
                gauge=vision.observe(Image.fromarray(rgb)).gauge
                if gauge:gauges.append(gauge)
        self.assertGreaterEqual(len(gauges),40)
        self.assertEqual({(g.top,g.bottom) for g in gauges},{(560.,810.)})
        # A remembered border must not make a dimmed/covered game actionable.
        self.assertIsNone(vision.observe(Image.fromarray((rgb*.5).astype(np.uint8))).gauge)
        vision.observe(Image.open(FIXTURES/'free.png'))
        self.assertIsNone(vision.gauge_bounds)

    def test_a_pond_live_delay_recovers_from_straight_prediction_starvation(self):
        rows=json.loads((FIXTURES/'live-a-timing.json').read_text())
        aim=Aim();straight=Aim();hits=[];old_hits=[]
        for index,row in enumerate(rows):
            if row['fish'] is None:aim=Aim();straight=Aim();continue
            g=Gauge(row['fish'],row['green'],row['height'],row['top'],row['bottom'],(620,1030))
            if straight.straight_ready(g,row['stamp'],row['t'],.025):old_hits.append(index)
            if aim.ready(g,row['stamp'],row['t']):
                arrival=row['t']+.025
                j=next((j for j in range(index+1,len(rows)) if rows[j]['stamp']>=arrival),None)
                if j is not None and rows[j]['fish'] is not None and rows[j-1]['fish'] is not None:
                    before,future=rows[j-1],rows[j]
                    self.assertLess(future['stamp']-before['stamp'],.08)
                    fraction=(arrival-before['stamp'])/(future['stamp']-before['stamp'])
                    error=(before['fish']-before['green'])*(1-fraction)+(future['fish']-future['green'])*fraction
                    hits.append(row['stamp'])
                    self.assertLessEqual(abs(error),future['height']*.25)
        self.assertFalse(old_hits)
        self.assertTrue(hits);self.assertLess(hits[0],25)

    def test_a_failed_pull_requires_overlap_across_clock_uncertainty(self):
        # Actual last eight observations logged for the October 9 A Pond miss.
        samples=[(-.241,775,626),(-.200,781,633),(-.166,770,637.5),
                 (-.135,759,641),(-.101,749,646),(-.068,738,650),
                 (-.035,727,655),(0,716,659)]
        exact=Aim();bounded=Aim()
        for stamp,fish,green in samples:
            gauge=Gauge(fish,green,57,559,810,(620,1030))
            old=exact.ready(gauge,stamp,stamp+.1)
            safe=bounded.ready(gauge,stamp,stamp+.1,timing_uncertainty=.07)
        self.assertTrue(old);self.assertFalse(safe)

    def test_b_does_not_invent_a_turn_outside_learned_bounds(self):
        aim=BounceAim();gauge=Gauge(715,776,57,559,810,(620,1030))
        for stamp in np.linspace(-2,0,61):aim.observe(gauge,float(stamp))
        with patch.object(aim,'fit',side_effect=[(1,585,785,250,715),(1,599,768,170,776)]):
            self.assertFalse(aim.ready(gauge,0,.144,.025))

    def test_new_a_b_recording_has_safe_first_pull_across_arrival_window(self):
        recordings=json.loads((FIXTURES/'oct9-ab-timing.json').read_text())
        for pond,rows in recordings.items():
            for age in (.10,.14,.18):
                with self.subTest(pond=pond,age=age):
                    aim=Aim();hit=None
                    for index,row in enumerate(rows):
                        if row['fish'] is None:aim=Aim();continue
                        gauge=Gauge(*[row[k] for k in ('fish','green','height','top','bottom')],(620,1030))
                        if aim.ready(gauge,row['t'],row['t']+age,timing_uncertainty=.07):
                            hit=index;break
                    self.assertIsNotNone(hit)
                    self.assertLess(rows[hit]['t']-rows[0]['t'],8)
                    for delta in (age+.025-.07,age+.025,age+.05):
                        arrival=rows[hit]['t']+delta
                        j=next(j for j in range(hit+1,len(rows)) if rows[j]['t']>=arrival)
                        before,after=rows[j-1],rows[j]
                        fraction=(arrival-before['t'])/(after['t']-before['t'])
                        error=(before['fish']-before['green'])*(1-fraction)+(after['fish']-after['green'])*fraction
                        self.assertLessEqual(abs(error),gauge.height*.36)

    def test_calibrated_timing_keeps_a_b_s_ponds_actionable(self):
        for pond in ('a','b','s'):
            rows=json.loads((FIXTURES/f'live-{pond}-timing.json').read_text());aim=Aim();hit=None
            for row in rows:
                if row['fish'] is None:aim=Aim();continue
                gauge=Gauge(*[row[k] for k in ('fish','green','height','top','bottom')],(620,1030))
                if aim.ready(gauge,row['stamp'],row['t'],timing_uncertainty=.07):
                    hit=row['stamp'];break
            self.assertIsNotNone(hit,pond);self.assertLess(hit,15,pond)

    def test_scaled_video_touch_uses_encoded_dimensions(self):
        f=FastCapture.__new__(FastCapture);f.size=(900,1600);f.input_size=(536,960)
        f.lock=threading.Lock();f.stopped=threading.Event();f.frame=(None,10)
        f.touch_connection=Mock();f.tap(420,710)
        down=struct.unpack('>BBQiiHHHII',f.touch_connection.sendall.call_args.args[0][:32])
        self.assertEqual(down[3:7],(420,710,536,960))
        with self.assertRaises(DeviceError):f.tap(700,1200)

    def test_prediction_expiring_during_fit_never_pulls(self):
        rows=json.loads((FIXTURES/'live-a-timing.json').read_text())
        aim=Aim()
        for row in rows[:300]:
            if row['fish'] is None:aim=Aim();continue
            g=Gauge(row['fish'],row['green'],row['height'],row['top'],row['bottom'],(620,1030))
            self.assertFalse(aim.ready(g,row['stamp'],row['t'],clock=lambda:row['t']+.3))

    def test_measured_live_delay_finds_safe_pull_instead_of_starving(self):
        rows=json.loads((FIXTURES/'live-b-timing.json').read_text())
        aim=Aim();hits=[]
        for index,row in enumerate(rows):
            if row['fish'] is None:aim=Aim();continue
            g=Gauge(row['fish'],row['green'],row['height'],row['top'],row['bottom'],(620,1030))
            if aim.ready(g,row['stamp'],row['t']):
                future=next((f for f in rows[index+1:] if f['stamp']>=row['t']+.025),None)
                if future and future['fish'] is not None:
                    hits.append(row['stamp'])
                    self.assertLessEqual(abs(future['fish']-future['green']),future['height']*.25)
        self.assertTrue(hits);self.assertLess(hits[0],8)

    def test_recorded_ponds_predict_middle_at_input_arrival(self):
        cv2.setNumThreads(2)
        for pond in ('beginner','b','a','s'):
            with self.subTest(pond=pond),np.load(FIXTURES/f'{pond}.npz') as data:
                frames=np.cumsum(data['delta'],axis=0,dtype=np.uint8)
                vision=Vision();aim=Aim();gauges=[];actions=[]
                for i,crop in enumerate(frames):
                    rgb=np.zeros((int(data['height']),780,3),np.uint8)
                    rgb[540:850,420:515]=crop;rgb[940:1120,550:710]=data['pull']
                    g=vision.observe(Image.fromarray(rgb)).gauge;gauges.append(g)
                    # 40ms video/processing age plus the default 25ms input lead.
                    if g and aim.ready(g,i/30,i/30+.04):actions.append(i)
                self.assertTrue(actions,pond+' did not find an alignment')
                first=actions[0];arrival=gauges[first+2]
                self.assertIsNotNone(arrival)
                self.assertLessEqual(abs(arrival.fish-arrival.green),arrival.height*.25)

    def test_recorded_menu_free_bait_and_reward(self):
        vision=Vision()
        free=vision.observe(Image.open(FIXTURES/'free.png'))
        self.assertIsNotNone(free.start);self.assertTrue(free.free);self.assertTrue(free.raid_off)
        bait=vision.observe(Image.open(FIXTURES/'bait.png'))
        self.assertIsNotNone(bait.start);self.assertFalse(bait.free)
        reward=vision.observe(Image.open(FIXTURES/'reward.png'))
        self.assertIsNotNone(reward.reward);self.assertIsNone(reward.gauge)
        dark=Image.fromarray((np.asarray(Image.open(FIXTURES/'free.png'))*.5).astype(np.uint8))
        self.assertIsNone(vision.observe(dark).start)

    def test_pull_once_count_only_reward_and_confirm_before_finishing(self):
        p=Policy(1);g=Gauge(650,650,60,560,815,(620,1030))
        self.assertEqual(p.next(Screen(gauge=g),0,True)[0],'pull')
        p.sent('pull',0)
        for t in (1,5,10):self.assertIsNone(p.next(Screen(gauge=g),t,True))
        self.assertEqual(p.catches,0)
        reward=Screen(reward=(390,850))
        self.assertIsNone(p.next(reward,11));self.assertEqual(p.catches,1)
        for t in (12,15,15.999):self.assertIsNone(p.next(reward,t))
        self.assertEqual(p.next(reward,16)[0],'confirm')
        p.sent('confirm',16)
        self.assertIsNone(p.next(reward,16.5));self.assertEqual(p.catches,1)
        self.assertEqual(p.next(reward,18)[0],'confirm')
        self.assertIsNone(p.next(Screen(start=(390,970),free=True,raid_off=True),19))
        self.assertTrue(p.done)

    def test_start_is_not_repeated_and_raid_or_bait_require_opt_in(self):
        menu=Screen(start=(390,970),free=True,raid_off=True)
        p=Policy(0);self.assertEqual(p.next(menu,0)[0],'start');p.sent('start',0)
        self.assertIsNone(p.next(menu,1))
        self.assertIsNone(Policy().next(Screen(start=(390,970),free=True),0))
        menu.free=False;p=Policy();self.assertIsNone(p.next(menu,0));self.assertTrue(p.done)
        self.assertEqual(Policy(bait=True).next(menu,0)[0],'start')
        self.assertIsNone(Policy(bait=True).next(menu,0,finish=True))

    def test_stale_duplicate_gap_and_stationary_frames_never_pull(self):
        g=Gauge(650,650,60,560,815,(620,1030));a=Aim()
        for t in (1,1.033,1.067,1.1):self.assertFalse(a.ready(g,t,t+.04))
        for t in (1,1.033,1.067):self.assertFalse(a.ready(g,t,t+.10))
        self.assertFalse(a.ready(g,2,2));self.assertEqual(len(a.samples),1)
        self.assertFalse(a.ready(g,2,2));self.assertEqual(len(a.samples),1)

    def test_direct_touch_protocol_and_no_fallback_after_disconnect(self):
        f=FastCapture.__new__(FastCapture);f.size=(780,1390);f.lock=threading.Lock()
        f.stopped=threading.Event();f.frame=(None,10);f.touch_connection=Mock()
        f.tap(620,1030);packet=f.touch_connection.sendall.call_args.args[0]
        self.assertEqual(len(packet),64)
        down=struct.unpack('>BBQiiHHHII',packet[:32]);up=struct.unpack('>BBQiiHHHII',packet[32:])
        self.assertEqual(down,(2,0,2**64-2,620,1030,780,1390,65535,0,0))
        self.assertEqual(up,(2,1,2**64-2,620,1030,780,1390,0,0,0))
        f.stopped.set()
        with self.assertRaises(DeviceError):f.tap(620,1030)
        f.touch_connection.sendall.assert_called_once()
        f.stopped.clear();f.touch_connection.sendall.side_effect=OSError('write interrupted')
        with self.assertRaisesRegex(DeviceError,'delivery is unknown') as error:f.tap(620,1030)
        self.assertNotIsInstance(error.exception,InputNotReady)
        self.assertEqual(f.touch_connection.sendall.call_count,2)

    def test_fishing_session_counts_and_persists_activity(self):
        session=Session({'activity':'Fishing'})
        session.handle('fishing_count',1)
        self.assertEqual(session.snapshot()['completed'],1)
        self.assertEqual(session.snapshot()['label'],'Fishing')

    def _check_recorded_worker(self,result_fixture,delay_first_pull=False,disconnect=None,normal_gaps=False):
        # Exercise the actual worker with recorded pixels, not precomputed detections.
        with np.load(FIXTURES/'b.npz') as data:
            frames=[]
            for crop in np.cumsum(data['delta'],axis=0,dtype=np.uint8):
                rgb=np.zeros((int(data['height']),780,3),np.uint8)
                rgb[540:850,420:515]=crop;rgb[940:1120,550:710]=data['pull']
                frames.append(Image.fromarray(rgb))
        reward=Image.open(FIXTURES/result_fixture);menu=Image.open(FIXTURES/'free.png')
        clock=SimpleNamespace(now=10.);calls=[];tap_times=[];feed=Mock();feed.index=0
        feed.reconnections=0;feed.error=None;feed.status='Reconnecting fishing input'
        recovery=SimpleNamespace(gap=6 if disconnect=='startup' else 0,triggered=False)
        polls=[0]
        def latest(**kwargs):
            clock.now+=1/30
            polls[0]+=1
            if normal_gaps:
                feed.status='Capture: direct framed LDPlayer video (android-uptime estimate).'
                if polls[0]%7==0:return None
            if clock.now>21:raise AssertionError('Fishing worker stalled')
            if recovery.gap:
                recovery.gap-=1
                if not recovery.gap:
                    feed.reconnections+=1
                    # Supply a complete moving segment after recovery, rather
                    # than running out of this short fixture and freezing it.
                    if disconnect=='before_pull':feed.index=0
                return None
            im=frames[min(feed.index,len(frames)-1)] if not calls else reward if len(calls)==1 else menu
            feed.index+=1
            return im,clock.now-.04
        def tap(x,y):
            if disconnect in ('before_pull','after_pull') and not recovery.triggered:
                recovery.triggered=True;recovery.gap=6
                if disconnect=='before_pull':raise InputNotReady('connection closed before sending')
            calls.append((x,y));tap_times.append(clock.now)
        feed.latest.side_effect=latest;feed.tap.side_effect=tap
        original_next=Policy.next;delayed=[]
        def policy_next(policy,*args):
            result=original_next(policy,*args)
            if delay_first_pull and result and result[0]=='pull' and not delayed:
                # Simulate logging/UI work delaying dispatch after a safe aim.
                delayed.append(clock.now);clock.now+=.030
            return result
        ctrl=SimpleNamespace(paused=threading.Event(),preview=threading.Event(),check=lambda:None,
            check_boundary=lambda:None,wait=lambda _:None,active_time=lambda:clock.now,finish_requested=False)
        events=[];adb=Mock();adb.screenshot.return_value=frames[0]
        with patch('legion.fishing.FastCapture',return_value=feed),patch('legion.fishing.time',SimpleNamespace(monotonic=lambda:clock.now)),patch.object(Policy,'next',policy_next):
            runner=FishingRunner(adb,{'fishing_runs':1},ctrl,lambda k,v:events.append((k,v)))
            runner.run()
        self.assertEqual(len(calls),2);self.assertEqual(runner.policy.pulls,1)
        if disconnect:
            self.assertEqual(feed.reconnections,1)
            self.assertTrue(any('connection restored' in str(v) for k,v in events))
        if delay_first_pull:
            self.assertTrue(delayed);self.assertGreater(tap_times[0],delayed[0]+.030)
        self.assertGreaterEqual(tap_times[1]-tap_times[0],5)
        if result_fixture=='failed.png':
            self.assertEqual((runner.policy.catches,runner.policy.failures),(0,1))
            self.assertFalse(any(k=='fishing_count' for k,v in events))
        else:
            self.assertEqual(runner.policy.catches,1);self.assertIn(('fishing_count',1),events)
        feed.close.assert_called_once();adb.tap.assert_not_called()
        if normal_gaps:
            self.assertFalse(any(k=='log' and v==feed.status for k,v in events))
            self.assertEqual(sum(k=='log' and v=='Tracking fish and green zone; waiting for the middle.' for k,v in events),1)

    def test_normal_capture_poll_gaps_do_not_repeat_progress_messages(self):
        self._check_recorded_worker('reward.png',normal_gaps=True)

    def test_runner_dispatches_one_pull_confirms_and_closes_capture(self):
        self._check_recorded_worker('reward.png')

    def test_worker_dismisses_recorded_failure_without_an_extra_attempt(self):
        self._check_recorded_worker('failed.png')

    def test_worker_discards_pull_delayed_after_prediction(self):
        self._check_recorded_worker('reward.png',delay_first_pull=True)

    def test_worker_waits_for_startup_recovery(self):
        self._check_recorded_worker('reward.png',disconnect='startup')

    def test_worker_reobserves_after_disconnect_before_unsent_pull(self):
        self._check_recorded_worker('reward.png',disconnect='before_pull')

    def test_worker_preserves_sent_pull_across_reconnection(self):
        self._check_recorded_worker('reward.png',disconnect='after_pull')


if __name__=='__main__':unittest.main()
