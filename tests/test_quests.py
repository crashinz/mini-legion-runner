import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from legion.engine import Control,Stopped
from legion.quests import QuestPolicy,QuestRunner,Observation,Action,observe,labels,blue,same_title


ROOT=Path(__file__).parent/'fixtures'/'quests'


def fixture(name):return Image.open(ROOT/f'{name}.png').convert('RGB')


class Clock(Control):
    def __init__(self):super().__init__();self.now=0
    def active_time(self):return self.now
    def wait(self,seconds):self.check();self.now+=seconds


class QuestsTests(unittest.TestCase):
    def test_recorded_world_and_dialog_controls(self):
        start=observe(fixture('working'))
        self.assertTrue(start.world);self.assertEqual(len(start.labels),1)
        self.assertFalse(start.labels[0].ready)
        ready=observe(fixture('ready'))
        self.assertTrue(ready.labels[0].ready)
        for name,attribute in [('complete','complete'),('accept','accept'),('reward','confirm'),
                               ('teleport','teleport'),('return-teleport','teleport')]:
            with self.subTest(name=name):self.assertIsNotNone(getattr(observe(fixture(name)),attribute))
        for name in ('npc','complete','accept'):
            obs=observe(fixture(name));self.assertFalse(obs.world)
            self.assertEqual(len(obs.labels),1)
            self.assertTrue(same_title(start.labels[0].mask,obs.labels[0].mask))

    def test_blue_marker_is_required_and_other_quest_identity_is_rejected(self):
        image=fixture('working');a=np.asarray(image).copy();b=blue(a)>0
        a[b]=(40,240,45)
        self.assertEqual(labels(Image.fromarray(a),True),[])
        original=observe(image).labels[0].mask
        different=original.copy();different[:,:85]=np.flip(different[:,:85],axis=1)
        self.assertFalse(same_title(original,different))

    def test_rewards_or_complete_button_alone_cannot_start_quest_run(self):
        policy=QuestPolicy()
        self.assertIsNone(policy.next(observe(fixture('complete')),0))
        self.assertIsNone(policy.next(observe(fixture('reward')),1))
        self.assertEqual(policy.completed,0)

    def test_obscured_detail_button_never_makes_its_title_a_click_target(self):
        policy=QuestPolicy();policy.next(observe(fixture('working')),0)
        image=fixture('complete');image.paste((70,65,50),(265,948,499,1050))
        obs=observe(image)
        self.assertEqual(len(obs.labels),1)
        self.assertFalse(obs.labels[0].link)
        self.assertIsNone(policy.next(obs,5))
        self.assertEqual(policy.next(observe(fixture('npc')),6).kind,'quest')

    def test_npc_retry_does_not_delay_next_accept_screen(self):
        policy=QuestPolicy();policy.next(observe(fixture('working')),0)
        selected=policy.next(observe(fixture('npc')),3);policy.sent(selected,3)
        self.assertIsNone(policy.next(observe(fixture('npc')),4))
        self.assertEqual(policy.next(observe(fixture('accept')),4).kind,'accept')

    def test_teleport_requires_quest_navigation_and_matching_word_plus_orb(self):
        policy=QuestPolicy();obs=observe(fixture('teleport'))
        self.assertEqual(policy.next(obs,0).kind,'follow')
        policy.sent(Action('follow',(100,990)),0)
        self.assertEqual(policy.next(obs,2).kind,'teleport')
        self.assertNotEqual(getattr(policy.next(obs,65),'kind',None),'teleport')
        im=fixture('teleport');im.paste((70,65,50),(280,748,445,801))
        self.assertIsNone(observe(im).teleport)

    def test_stalled_progress_retries_same_quest_not_main_quest(self):
        policy=QuestPolicy(retry_after=30);obs=observe(fixture('working'))
        first=policy.next(obs,0);policy.sent(first,0)
        self.assertIsNone(policy.next(obs,5))
        retry=policy.next(obs,31)
        self.assertEqual(retry,first)
        self.assertGreater(retry.point[1],970)

    def test_ready_objective_returns_to_npc_without_waiting_for_stall(self):
        policy=QuestPolicy();first=policy.next(observe(fixture('working')),0);policy.sent(first,0)
        self.assertEqual(policy.next(observe(fixture('ready')),2).kind,'return')

    def test_count_waits_for_observed_reward_and_two_disappearance_frames(self):
        policy=QuestPolicy();policy.next(observe(fixture('working')),0)
        policy.sent(Action('complete',(380,1000)),2)
        self.assertIsNone(policy.next(observe(fixture('npc')),4))
        self.assertEqual(policy.completed,0)
        confirm=policy.next(observe(fixture('reward')),5)
        self.assertEqual(confirm.kind,'confirm');policy.sent(confirm,5)
        policy.next(observe(fixture('npc')),6)
        self.assertEqual(policy.completed,0)
        policy.next(observe(fixture('npc')),7)
        self.assertEqual(policy.completed,1);self.assertTrue(policy.done)
        self.assertIsNone(policy.next(observe(fixture('accept')),9))

    def test_missed_reward_cannot_silently_accept_an_extra_cycle(self):
        policy=QuestPolicy();policy.next(observe(fixture('working')),0)
        policy.sent(Action('complete',(380,1000)),2)
        self.assertIsNone(policy.next(observe(fixture('npc')),20))
        self.assertIsNone(policy.next(observe(fixture('accept')),22))
        self.assertEqual(policy.completed,0)
        self.assertEqual(policy.next(observe(fixture('complete')),25).kind,'complete')

    def test_no_navigation_input_during_visible_combat_progress(self):
        policy=QuestPolicy();obs=observe(fixture('working'))
        policy.sent(policy.next(obs,0),0)
        for t in (2,10,30,60):self.assertIsNone(policy.next(obs,t))

    def test_ambiguous_tracker_does_not_pick_an_arbitrary_quest(self):
        obs=observe(fixture('working'));obs.labels*=2
        self.assertIsNone(QuestPolicy().next(obs,0))

    def test_runner_two_complete_cycles_and_finite_limit(self):
        class Device:
            def __init__(self):self.stage='working';self.taps=[];self.combat_frames=0
            def screenshot(self):
                if self.stage=='combat':
                    self.combat_frames+=1
                    if self.combat_frames>=5:self.stage='ready'
                    else:return fixture('working')
                return fixture(self.stage)
            def tap(self,x,y):
                self.taps.append((self.stage,x,y))
                transitions={'working':'teleport','teleport':'combat','ready':'npc',
                             'npc':'complete' if sum(s=='complete' for s,*_ in self.taps)==sum(s=='accept' for s,*_ in self.taps) else 'accept',
                             'complete':'reward','reward':'npc','accept':'working'}
                self.stage=transitions[self.stage]
                if self.stage=='working':self.combat_frames=0
        device=Device();clock=Clock();events=[]
        runner=QuestRunner(device,{'quest_runs':2},clock,lambda *event:events.append(event))
        # Bound this fake-world test so a state-machine regression cannot hang.
        original_wait=clock.wait
        def bounded_wait(seconds):
            if clock.now>80:raise AssertionError(f'Quest loop stuck: {device.stage}, {runner.policy.phase}')
            original_wait(seconds)
        clock.wait=bounded_wait
        runner.run()
        self.assertEqual(runner.policy.completed,2)
        kinds=[s for s,*_ in device.taps]
        self.assertEqual(kinds.count('reward'),2)
        self.assertEqual(kinds.count('accept'),1)
        self.assertEqual(kinds.count('teleport'),2)

    def test_stop_prevents_any_quest_input(self):
        class Device:
            def screenshot(self):return fixture('working')
            def tap(self,*args):raise AssertionError('Input after stop')
        control=Clock();control.stop.set()
        with self.assertRaises(Stopped):QuestRunner(Device(),{},control).run()

    def test_changed_second_screen_discards_pending_click(self):
        class Device:
            def __init__(self,control):self.i=0;self.control=control
            def screenshot(self):
                self.i+=1
                if self.i>=3:self.control.stop.set()
                return fixture('working') if self.i==1 else Image.new('RGB',(780,1387))
            def tap(self,*args):raise AssertionError('Changed screen was clicked')
        control=Clock()
        with self.assertRaises(Stopped):QuestRunner(Device(control),{},control).run()


if __name__=='__main__':unittest.main()
