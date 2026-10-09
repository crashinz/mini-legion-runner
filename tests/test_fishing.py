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

from legion.fishing import Aim,Gauge,Policy,Screen,Vision,FishingRunner
from legion.capture import FastCapture
from legion.adb import DeviceError
from legion.session import Session

FIXTURES=Path(__file__).parent/'fixtures'/'fishing'


class FishingTests(unittest.TestCase):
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
                future=next((f for f in rows[index+1:] if f['stamp']>=row['t']+.025),None)
                if future and future['fish'] is not None:
                    hits.append(row['stamp'])
                    self.assertLessEqual(abs(future['fish']-future['green']),future['height']*.25)
        self.assertFalse(old_hits)
        self.assertTrue(hits);self.assertLess(hits[0],12)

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

    def test_fishing_session_counts_and_persists_activity(self):
        session=Session({'activity':'Fishing'})
        session.handle('fishing_count',1)
        self.assertEqual(session.snapshot()['completed'],1)
        self.assertEqual(session.snapshot()['label'],'Fishing')

    def test_runner_dispatches_one_pull_confirms_and_closes_capture(self):
        # Exercise the actual worker with recorded pixels, not precomputed detections.
        with np.load(FIXTURES/'b.npz') as data:
            frames=[]
            for crop in np.cumsum(data['delta'],axis=0,dtype=np.uint8):
                rgb=np.zeros((int(data['height']),780,3),np.uint8)
                rgb[540:850,420:515]=crop;rgb[940:1120,550:710]=data['pull']
                frames.append(Image.fromarray(rgb))
        reward=Image.open(FIXTURES/'reward.png');menu=Image.open(FIXTURES/'free.png')
        clock=SimpleNamespace(now=10.);calls=[];tap_times=[];feed=Mock();feed.index=0
        def latest(**kwargs):
            clock.now+=1/30
            if clock.now>21:raise AssertionError('Fishing worker stalled')
            im=frames[min(feed.index,len(frames)-1)] if not calls else reward if len(calls)==1 else menu
            feed.index+=1
            return im,clock.now-.04
        def tap(x,y):calls.append((x,y));tap_times.append(clock.now)
        feed.latest.side_effect=latest;feed.tap.side_effect=tap
        ctrl=SimpleNamespace(paused=threading.Event(),preview=threading.Event(),check=lambda:None,
            check_boundary=lambda:None,wait=lambda _:None,active_time=lambda:clock.now,finish_requested=False)
        events=[];adb=Mock();adb.screenshot.return_value=frames[0]
        with patch('legion.fishing.FastCapture',return_value=feed),patch('legion.fishing.time',SimpleNamespace(monotonic=lambda:clock.now)):
            runner=FishingRunner(adb,{'fishing_runs':1},ctrl,lambda k,v:events.append((k,v)))
            runner.run()
        self.assertEqual(len(calls),2);self.assertEqual(runner.policy.pulls,1)
        self.assertGreaterEqual(tap_times[1]-tap_times[0],5)
        self.assertEqual(runner.policy.catches,1);self.assertIn(('fishing_count',1),events)
        feed.close.assert_called_once();adb.tap.assert_not_called()


if __name__=='__main__':unittest.main()
