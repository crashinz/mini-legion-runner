from datetime import datetime
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import numpy as np

from legion.engine import Control,Runner,TimedStop
from legion.session import History,Session,timer_seconds
from legion.quests import QuestPolicy,QuestRunner,Action,observe
from test_runner import config,FastControl
from test_quests import fixture,Clock


class Now:
    def __init__(self):self.value=0.
    def __call__(self):return self.value


def timed(behavior='Finish current',activity='Repeatable quests'):
    return dict(activity=activity,stop_mode='After minutes',stop_minutes=1,stop_behavior=behavior)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.history=History(Path(self.temp.name)/'history.json');self.now=Now()
        self.title=observe(fixture('working')).labels[0].mask

    def session(self,**overrides):return Session(dict(activity='Repeatable quests',**overrides),self.history,self.now)

    def test_clock_time_rolls_to_next_day_and_duration_validation(self):
        cfg={'stop_mode':'At clock time','stop_clock':'00:15'}
        self.assertEqual(timer_seconds(cfg,datetime(2026,10,6,23,45)),1800)
        self.assertEqual(timer_seconds(cfg,datetime(2026,10,6,0,15)),86400)
        for text in ('24:00','12:75','noon'):
            with self.assertRaises(ValueError):timer_seconds(dict(cfg,stop_clock=text))
        for minutes in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):timer_seconds(dict(stop_mode='After minutes',stop_minutes=minutes))
        self.assertIsNone(timer_seconds({}))

    def test_immediate_limit_interrupts_paused_control(self):
        control=Control();control.session=Session(timed('Stop immediately'),clock=self.now)
        control.paused.set();self.now.value=60
        with self.assertRaises(TimedStop):control.check()

    def test_graceful_limit_allows_current_work_but_blocks_boundary(self):
        control=Control();control.session=Session(timed(),clock=self.now);self.now.value=60
        control.check()
        with self.assertRaises(TimedStop):control.check_boundary()

    def test_duration_counts_pauses_but_efficiency_excludes_them(self):
        session=Session(timed(),self.history,self.now)
        session.handle('quest_identity',self.title)
        self.history.edit(session.quest_id,'Bug Clean',50)
        self.now.value=10;session.handle('quest_count',1)  # Partial initial quest.
        self.now.value=20;session.pause(True)
        self.now.value=80;self.assertTrue(session.finish_due);session.pause(False)
        self.now.value=100;session.handle('quest_count',2)
        result=session.snapshot()
        self.assertEqual(result['elapsed'],100);self.assertEqual(result['active'],40)
        self.assertEqual(result['average'],30);self.assertEqual(result['per_hour'],120)
        self.assertEqual(result['rep'],100)

    def test_only_confirmed_counts_add_rep_and_first_cycle_is_excluded(self):
        session=self.session();session.handle('quest_identity',self.title)
        self.history.edit(session.quest_id,'Bug Clean',50)
        session.handle('log','Quest action: complete.');session.handle('stage','Confirming rewards')
        self.assertEqual(session.snapshot()['rep'],0)
        self.now.value=8;session.handle('quest_count',1);session.handle('quest_count',1)
        self.assertEqual(session.completed,1);self.assertEqual(session.rep,50)
        self.assertIsNone(session.snapshot()['average'])
        self.now.value=128;session.handle('quest_count',2)
        self.assertEqual(session.snapshot()['per_hour'],30)
        self.assertEqual(self.history.rows()[0]['cycle_rep'],50)
        self.assertEqual(self.history.rows()[0]['rep'],100)

    def test_history_matches_npc_font_and_persists_reward_without_backfill(self):
        key=self.history.identify(self.title)
        self.history.record(key,None)  # Unknown reward at first.
        self.history.edit(key,'Bug Clean',50);self.history.record(key,60)
        loaded=History(self.history.path)
        native=observe(fixture('npc-native')).labels[0].mask
        self.assertEqual(loaded.identify(native),key)
        row=loaded.rows()[0]
        self.assertEqual((row['completed'],row['rep'],row['rep_known']),(2,50,1))
        different=self.title.copy();different[:,:85]=np.flip(different[:,:85],axis=1)
        second=loaded.identify(different)
        self.assertNotEqual(key,second);self.assertIsNone(loaded.quest(second)['rep_per_turn'])

    def test_end_is_idempotent_and_clock_does_not_keep_running(self):
        session=self.session();self.now.value=30;session.finish('Stopped')
        self.now.value=300;session.finish('Other result')
        self.assertEqual(session.snapshot()['elapsed'],30)
        self.assertEqual(len(self.history.data['sessions']),1)
        self.assertEqual(self.history.data['sessions'][0]['reason'],'Stopped')

    def test_corrupt_history_is_not_overwritten(self):
        self.history.path.write_text('broken')
        loaded=History(self.history.path);self.assertIsNotNone(loaded.error)
        loaded.identify(self.title)
        self.assertEqual(self.history.path.read_text(),'broken')

    def test_observed_rewards_override_saved_amounts_and_unknown_is_not_guessed(self):
        session=self.session();session.handle('quest_identity',self.title)
        self.history.edit(session.quest_id,'Bug Clean',50,bound_gold=10,blue_crystals=8)
        session.handle('quest_rewards',dict(rep=75,bound_gold=25,blue_crystals=12))
        self.assertEqual(session.snapshot()['blue_crystals'],0)
        session.handle('quest_count',1);session.handle('quest_count',1)
        session.handle('quest_rewards',dict(rep=None,bound_gold=30,blue_crystals=None))
        self.now.value=60;session.handle('quest_count',2)
        s=session.snapshot()
        self.assertEqual((s['rep'],s['bound_gold'],s['blue_crystals']),(75,55,12))
        self.assertEqual((s['rep_known'],s['bound_gold_known'],s['blue_crystals_known']),(1,2,1))
        q=History(self.history.path).rows()[0]
        self.assertEqual((q['completed'],q['blue_crystals'],q['blue_crystals_per_turn']),(2,12,12))

    def test_old_rep_history_migrates_without_inventing_currency(self):
        key=self.history.identify(self.title);self.history.edit(key,'Bug Clean',50)
        self.history.record(key,None);self.history.record(key,60)
        old=json.loads(self.history.path.read_text())
        q=old['quests'][0]
        for field in list(q):
            if 'bound_gold' in field or 'blue_crystals' in field:del q[field]
        self.history.path.write_text(json.dumps(old))
        restored=History(self.history.path);self.assertIsNone(restored.error)
        self.assertEqual(restored.quest(key)['rep'],100)
        self.assertIsNone(restored.quest(key)['bound_gold_per_turn'])
        self.assertEqual(restored.quest(key)['blue_crystals_known'],0)
        restored.edit(key,'Bug Clean',50,bound_gold=10,blue_crystals=8)
        restored.record(key,60)
        row=History(restored.path).quest(key)
        self.assertEqual((row['completed'],row['rep'],row['bound_gold'],row['blue_crystals']),(3,150,10,8))
        self.assertEqual(row['bound_gold_known'],1)

    def test_currency_changes_apply_only_to_future_verified_turn_ins(self):
        session=self.session();session.handle('quest_identity',self.title)
        self.history.edit(session.quest_id,'Bug Clean',50,bound_gold=10,blue_crystals=8)
        self.now.value=5;session.handle('quest_count',1)
        session.handle('quest_count',1)  # Same verification repeated.
        self.history.edit(session.quest_id,'Bug Clean',50,bound_gold=20,blue_crystals=0)
        self.now.value=65;session.handle('quest_count',2)
        snap=session.snapshot()
        self.assertEqual((snap['bound_gold'],snap['blue_crystals']),(30,8))
        self.assertEqual((snap['bound_gold_hour'],snap['blue_crystals_hour']),(1200,0))
        self.assertEqual((snap['bound_gold_known'],snap['blue_crystals_known']),(2,2))
        session.finish('Test completed')
        saved=History(self.history.path).data['sessions'][0]
        self.assertEqual((saved['bound_gold'],saved['blue_crystals']),(30,8))

    def test_renaming_quest_preserves_configured_currencies(self):
        key=self.history.identify(self.title)
        self.history.edit(key,'Bug Clean',50,bound_gold=10,blue_crystals=8)
        self.history.edit(key,'Renamed',50)
        self.assertEqual(self.history.quest(key)['bound_gold_per_turn'],10)
        with self.assertRaises(ValueError):self.history.edit(key,'Bad',50,blue_crystals=-1)

    def test_quest_policy_stops_at_reward_boundary_before_reaccept(self):
        policy=QuestPolicy(limit=0);policy.next(observe(fixture('working')),0)
        policy.sent(Action('complete',(380,1000)),1)
        policy.next(observe(fixture('reward')),3,finish=True)
        policy.next(observe(fixture('npc')),4,finish=True)
        self.assertIsNone(policy.next(observe(fixture('npc')),5,finish=True))
        self.assertEqual(policy.completed,1);self.assertFalse(policy.cycle_active)
        self.assertIsNone(policy.next(observe(fixture('accept')),6,finish=True))

    def test_quest_runner_finishes_pending_reward_without_accepting_next(self):
        clock=Clock();clock.session=Session(timed(),clock=lambda:clock.now)
        class Device:
            stage='npc';taps=[]
            def screenshot(self):return fixture(self.stage)
            def tap(self,x,y):
                self.taps.append(self.stage)
                self.stage={'npc':'complete','complete':'reward','reward':'npc'}[self.stage]
                if self.stage=='reward':clock.now=61
        device=Device();events=[];runner=QuestRunner(device,{'quest_runs':0},clock,lambda *args:events.append(args))
        with self.assertRaises(TimedStop):runner.run()
        self.assertEqual(device.taps,['npc','complete','reward'])
        self.assertIn(('quest_count',1),events)

    def test_deadline_after_fresh_quest_confirmation_blocks_its_accept(self):
        clock=Clock();clock.session=Session(timed(),clock=lambda:clock.now)
        class Device:
            count=0
            def screenshot(self):
                self.count+=1
                if self.count==2:clock.now=61
                return fixture('accept')
            def tap(self,*args):raise AssertionError('Started another quest after deadline')
        runner=QuestRunner(Device(),{'quest_runs':0},clock)
        runner.policy.target=self.title;runner.policy.cycle_active=False;runner.policy.phase='reaccept'
        with self.assertRaises(TimedStop):runner.run()

    def test_dungeon_limit_during_fight_claims_rewards_without_new_entry(self):
        cfg=config();cfg['runs']=0
        control=FastControl();control.session=Session(timed(activity='Dungeons'),clock=self.now)
        runner=Runner(None,cfg,control);fought=[];loot=[]
        runner.start_encounter=lambda index:object()
        def fight(index,hit):fought.append(index);self.now.value=61
        runner.wait_for_boss=fight;runner.restart=lambda:loot.append(len(runner.cfg['restart']))
        with self.assertRaises(TimedStop):runner.run()
        self.assertEqual(fought,list(range(8)));self.assertEqual(loot,[3])

    def test_dungeon_deadline_during_loot_stops_before_again(self):
        cfg=config();control=FastControl();control.session=Session(timed(activity='Dungeons'),clock=self.now)
        runner=Runner(None,cfg,control);steps=[]
        def step(index,row):steps.append(index);self.now.value=61
        runner.restart_step=step
        with self.assertRaises(TimedStop):runner.restart()
        self.assertEqual(steps,[0,1,2])

    def test_dungeon_deadline_during_button_capture_blocks_input(self):
        cfg=config();control=FastControl();control.session=Session(timed(activity='Dungeons'),clock=self.now)
        runner=Runner(None,cfg,control)
        from legion.vision import Hit
        calls=[]
        def screen():
            calls.append(1)
            if len(calls)==3:self.now.value=61
            return Image.new('RGB',(780,1387))
        runner.screen=screen;runner.step_hit=lambda *args:Hit(100,100,1,20,20)
        runner.tap=lambda *args:self.fail('Restart input after deadline')
        with self.assertRaises(TimedStop):runner.restart_step(3,cfg['restart'][3])


if __name__=='__main__':unittest.main()
