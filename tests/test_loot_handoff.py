"""Action-sensitive loot permission and combat-to-next-boss handoffs."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from PIL import ImageDraw

from legion.engine import Runner,RunError,Stopped
from legion.held_joystick import HeldJoystick
from legion.solo_loot import reward_action,ticket_open,world_chest
from legion.vision import Hit
from test_runner import FastControl,config,fixture


class HandoffClock(FastControl):
    def __init__(self):
        super().__init__();self.now=100.;self.on_check=None

    def check(self):
        super().check()
        callback,self.on_check=self.on_check,None
        if callback:callback()

    def wait(self,seconds):
        self.now+=seconds;self.check()


class LootHandoffTests(unittest.TestCase):
    def test_open_is_withheld_when_pause_changes_price_or_permission(self):
        free=fixture('solo-loot-108');ticket=fixture('solo-loot-ticket')
        larger_cost=ticket.copy()
        ImageDraw.Draw(larger_cost).rectangle((454,893,463,910),fill='black')
        self.assertIsNone(ticket_open(larger_cost))
        for initial,changed,allowed,revoke in (
                (free,ticket,False,False),(ticket,larger_cost,True,False),(ticket,ticket,True,True)):
            for change_after_read in (2,3):
                with self.subTest(allowed=allowed,revoke=revoke,change_after_read=change_after_read):
                    clock=HandoffClock();device=Mock()
                    cfg=config();cfg.update(avoidance_mode='Off',solo_loot_tickets=allowed)
                    runner=Runner(device,cfg,clock);runner.native_size=(780,1387)
                    runner.solo_loot_progress={0:dict(opened=False,confirmed=False,skull_verified=True,
                                                     chest_clicked_at=0.)}
                    state={'image':initial,'reads':0,'changed':False}
                    def resume_on_changed_dialog():
                        clock.paused.set()
                        state['image']=changed;state['changed']=True
                        clock.now+=3.
                        if revoke:runner.cfg['solo_loot_tickets']=False
                        clock.paused.clear()
                    def screen(**kwargs):
                        state['reads']+=1;clock.now+=.2
                        self.assertLess(state['reads'],10,'Changed permission should stop this collection attempt')
                        image=state['image'].copy()
                        if state['reads']==change_after_read:clock.on_check=resume_on_changed_dialog
                        return image
                    runner.screen=screen
                    with patch('legion.engine.time.monotonic',side_effect=lambda:clock.now):
                        with self.assertRaisesRegex(RunError,'not visibly free'):
                            runner.collect_solo_chest(0,drain=False)
                    self.assertTrue(state['changed'])
                    device.tap.assert_not_called()
                    self.assertFalse(runner.solo_loot_progress[0]['opened'])
                    self.assertFalse(runner.solo_loot_progress[0].get('awaiting_reward',False))

    def test_pause_and_resume_during_validation_requires_another_frame(self):
        runner=object.__new__(Runner);runner.control=HandoffClock()
        runner.held_joystick=None;runner.native_size=(780,1387);runner.adb=Mock()
        state={'dialog':'free'}
        runner.screen=Mock(side_effect=lambda:state['dialog'])
        def validate(dialog):
            if dialog!='free':return None
            runner.control.paused.set()
            state['dialog']='paid'
            runner.control.paused.clear()
            return 390,960
        self.assertFalse(runner.tap(390,960,validate))
        self.assertEqual(runner.control.paused_seconds,0.)  # No check observed the short pause.
        self.assertEqual(runner.control.paused.generation,1)
        self.assertEqual(runner.screen.call_count,2)
        runner.adb.tap.assert_not_called()

    def test_skull_closes_combat_before_ticket_reward_and_fresh_next_go(self):
        clock=HandoffClock();events=[]
        frames={name:fixture(file) for name,file in {
            'world':'solo-loot-102','ticket':'solo-loot-ticket',
            'reward':'solo-loot-181','empty':'solo-loot-185'}.items()}
        state={'phase':'first-go','reward_due':None,'restores':0,'skull_reads':0,'panel_hidden':False}
        capture=SimpleNamespace(joystick=True,stopped=threading.Event())
        capture.joystick_touch=lambda action,*point:events.append(('contact',action))
        def close_capture():capture.stopped.set();events.append(('capture-closed',))
        capture.close=close_capture
        scanner=SimpleNamespace(close=lambda:events.append(('scanner-closed',)),events=lambda:[],stats=lambda:{},set_panel=Mock())
        diagnostics=SimpleNamespace(close=lambda:events.append(('diagnostics-closed',)),error=None)
        device=SimpleNamespace(start_capture=lambda size:capture)
        with ExitStack() as stack:
            folder=stack.enter_context(tempfile.TemporaryDirectory())
            stack.enter_context(patch('legion.engine.data_dir',return_value=Path(folder)))
            stack.enter_context(patch('legion.engine.time.monotonic',side_effect=lambda:clock.now))
            stack.enter_context(patch('legion.engine.navigator_for_config',return_value=None))
            stack.enter_context(patch('legion.engine.FastWarningScanner',return_value=scanner))
            stack.enter_context(patch('legion.diagnostics.FightDiagnostics',return_value=diagnostics))
            stack.enter_context(patch('legion.engine.boss_bar',return_value=False))
            stack.enter_context(patch('legion.preclear.enemy_bars',return_value=0))
            stack.enter_context(patch('legion.engine.dungeon_visible',return_value=True))
            cfg=config();cfg.update(catalog_id='f1001',bosses=2,runs=1,clear_mobs=False,
                restart=[],selection_mode='portrait',solo_loot_tickets=True,avoidance_mode='Dodge',max_wait=30)
            runner=Runner(device,cfg,clock);runner.native_size=(780,1387)
            def hold(c,control):
                result=HeldJoystick(c,control,clock=lambda:clock.now,start_worker=False)
                self.assertTrue(result.steer((100,100),(170,100),clock.now,'escape'))
                return result
            stack.enter_context(patch('legion.held_joystick.HeldJoystick',side_effect=hold))
            def screen(**kwargs):
                clock.now+=.2
                self.assertLess(clock.now,145.,'Handoff failed to make progress')
                if state['phase']=='ticket-pending' and clock.now>=state['reward_due']:
                    state['phase']='reward'
                name={'first-go':'world','skull':'world','next-go':'world',
                      'ticket-pending':'ticket'}.get(state['phase'],state['phase'])
                image=frames[name].copy();image.info['phase']=state['phase']
                image.info['panel_hidden']=state['panel_hidden']
                runner.last_image=image;runner.capture_started=clock.now
                return image
            def panel(image,box,kind):
                hidden=image.info['panel_hidden']
                return Hit(15,700,1.,20,20) if kind==('expand' if hidden else 'collapse') else None
            stack.enter_context(patch('legion.engine.panel_control',side_effect=panel))
            def status(image,index,portrait):
                if image.info['phase']=='skull':
                    state['skull_reads']+=1
                    # A one-frame skull followed by Go must not finish combat.
                    kind='go' if state['skull_reads']==2 else 'skull'
                    return kind,Hit(610,500,1.,30,20)
                return 'go',Hit(610,500+100*index,1.,30,20)
            def click(x,y):
                phase=state['phase']
                if phase in ('first-go','next-go'):
                    index=0 if phase=='first-go' else 1
                    self.assertEqual((x,y),(610.,500.+100*index))  # Revalidated, never stale seek coordinates.
                    if index:
                        self.assertTrue(runner.solo_loot_progress[0]['confirmed'])
                        self.assertFalse(runner.solo_loot_progress[0]['awaiting_reward'])
                    events.append(('go',index));state['phase']='skull' if index==0 else 'next-combat'
                elif phase=='skull':
                    self.assertEqual((x,y),(15.,700.))
                    if runner.live_capture is None and not capture.stopped.is_set():
                        # A successful Go collapses the list before starting
                        # the workers. This is distinct from post-skull loot.
                        self.assertEqual(state['skull_reads'],0)
                        self.assertFalse(state['panel_hidden'])
                        state['panel_hidden']=True
                        events.append(('startup-collapse',))
                        return
                    if state['panel_hidden']:
                        self.assertFalse(capture.stopped.is_set())
                        state['panel_hidden']=False
                        events.append(('skull-inspection-expand',))
                        return
                    self.assertGreaterEqual(state['skull_reads'],4)
                    self.assertTrue(capture.stopped.is_set())
                    self.assertIsNone(runner.held_joystick)
                    self.assertIn(('contact',1),events)
                    self.assertIn(('scanner-closed',),events)
                    self.assertIn(('diagnostics-closed',),events)
                    events.append(('hide-for-chest',));state['phase']='world';state['panel_hidden']=True
                elif phase=='world':
                    hit=world_chest(frames['world'],None,0,0)
                    self.assertIsNotNone(hit);self.assertEqual((x,y),(hit.x,hit.y))
                    events.append(('world-chest',));state['phase']='ticket'
                elif phase=='ticket':
                    hit=ticket_open(frames['ticket']);self.assertEqual((x,y),(hit.x,hit.y))
                    events.append(('open-ticket',));state['phase']='ticket-pending'
                    state['reward_due']=clock.now+1.5
                elif phase=='reward':
                    hit=reward_action(frames['reward'])[1];self.assertEqual((x,y),(hit.x,hit.y))
                    events.append(('confirm',));state['phase']='empty'
                elif phase=='empty':
                    self.assertEqual((x,y),(15.,700.));state['restores']+=1
                    events.append(('restore',))
                    if state['restores']>1:
                        state['phase']='next-go';state['panel_hidden']=False
                else:self.fail(f'Unexpected input during {phase}')
            device.tap=click;runner.screen=screen
            runner.seek=Mock(return_value=('go',Hit(1,2,1.,30,20)))
            runner.visible=lambda image,only=None:{1 if image.info['phase']=='next-go' else 0:None}
            runner.row_status=status;runner.ensure_dungeon_screen=Mock()
            runner.check_defeat=Mock();runner.observe_warning=Mock(return_value=SimpleNamespace(state='clear'))
            runner.wait_combat_frame=lambda:clock.wait(.1)
            fight=runner.wait_for_boss
            def wait_for_boss(index,hit):
                if index==1:
                    self.assertIsNone(runner.positioning)
                    raise Stopped()
                return fight(index,hit)
            runner.wait_for_boss=wait_for_boss
            with self.assertRaises(Stopped):runner.run()
        self.assertEqual([event for event in events if event[0] in ('go','world-chest','open-ticket','confirm')],
                         [('go',0),('world-chest',),('open-ticket',),('confirm',),('go',1)])
        self.assertEqual(state['restores'],2)
        self.assertLess(events.index(('startup-collapse',)),events.index(('contact',0)))
        self.assertIn(('skull-inspection-expand',),events)
        self.assertEqual([call.args[0] for call in runner.seek.call_args_list],[0,1])


if __name__=='__main__':unittest.main()
