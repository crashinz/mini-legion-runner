"""Four-boss orchestration with recorded reward pixels and simulated combat.

This exercises run/recovery/collection together; it does not simulate Android
movement or establish that a live party escapes warnings.
"""
import unittest
from unittest.mock import Mock, patch
from PIL import Image
from pathlib import Path
from legion.engine import Runner, RunError
from legion.solo_loot import reward_action, ticket_open
from test_runner import config, FastControl


class DungeonFlowTests(unittest.TestCase):
    def test_four_solo_bosses_claim_every_reward_before_finish_despite_retries(self):
        cfg=config();cfg.update(catalog_id='f1001',bosses=4,runs=1,clear_mobs=True,
                                solo_loot_tickets=True,avoidance_mode='Off')
        control=FastControl();events=[];runner=Runner(Mock(),cfg,control,lambda *e:events.append(e))
        runner.native_size=(780,1387)
        root=Path(__file__).parent/'fixtures'
        frames={k:Image.open(root/v).convert('RGB') for k,v in {
            'chest':'solo-loot-102.png','free':'solo-loot-108.png',
            'ticket':'solo-loot-ticket.png','reward':'solo-loot-181.png',
            'tooltip':'mana-tooltip-180.png','empty':'solo-loot-185.png'}.items()}
        state={'boss':-1,'phase':'empty','clock':100.,'restore_failed':False,'combat_failed':False}
        actions=[];confirmed=[];encounters=[]
        def screen(**kwargs):
            state['clock']+=1
            self.assertLess(state['clock'],250, 'Run failed to progress through recorded rewards')
            runner.last_image=frames[state['phase']]
            return runner.last_image
        def click(x,y):
            phase=state['phase'];index=state['boss']
            actions.append((index,phase))
            if phase=='chest':state['phase']='ticket' if index in (1,3) else 'free'
            elif phase in ('ticket','free'):
                hit=ticket_open(frames[phase]) if phase=='ticket' else reward_action(frames[phase])[1]
                self.assertAlmostEqual(x,hit.x);self.assertAlmostEqual(y,hit.y)
                state['phase']='tooltip' if index==2 else 'reward'
            elif phase=='tooltip':state['phase']='reward'
            elif phase=='reward':confirmed.append(index);state['phase']='empty'
            else:self.fail('Unexpected click outside a recognized reward')
        def start(index):
            self.assertEqual(confirmed,list(range(index)), 'Next boss started before prior loot confirmation')
            state['boss']=index;state['phase']='chest';encounters.append(index)
            # Boss 2 was alive before mob clearing, but defeated by its end.
            return None if index==1 else Mock()
        def fight(index,hit):
            if index==2 and not state['combat_failed']:
                state['combat_failed']=True
                raise RunError('Capture interrupted; refresh this encounter')
        def restore():
            if confirmed==[0,1,2] and not state['restore_failed']:
                state['restore_failed']=True
                raise RunError('DG Goal toggle not visible yet')
        runner.screen=screen;runner.adb.tap=click
        runner.begin_ordered_list=Mock();runner.seek_ordered=Mock(return_value=('go',None))
        runner.seek=runner.seek_ordered;runner.clear_approach=Mock(return_value=True)
        runner.start_encounter=start;runner.wait_for_boss=Mock(side_effect=fight)
        runner.restore_boss_panel=Mock(side_effect=restore)
        runner.ensure_dungeon_screen=Mock();runner.visible=Mock(side_effect=lambda im:{state['boss']:None})
        runner.row_status=Mock(return_value=('skull',None));runner.restart_step=Mock()
        def panel(im,p,k):
            verified=runner.solo_loot_progress.get(state['boss'],{}).get('skull_verified')
            return Mock() if k=='expand' and verified else None
        with patch('legion.engine.time.monotonic',side_effect=lambda:state['clock']), \
             patch('legion.engine.dungeon_visible',return_value=True), \
             patch('legion.engine.panel_control',side_effect=panel):
            runner.run()
        self.assertEqual(encounters,[0,1,2,3]);self.assertEqual(confirmed,[0,1,2,3])
        self.assertEqual([i for i,p in actions if p=='ticket'],[1,3])
        self.assertEqual([i for i,p in actions if p=='free'],[0,2])
        self.assertIn((2,'tooltip'),actions)
        self.assertTrue(state['restore_failed']);self.assertTrue(state['combat_failed'])
        self.assertTrue(all(p['confirmed'] for p in runner.solo_loot_progress.values()))
        runner.restart_step.assert_not_called()  # Final solo run never enters another dungeon.
        self.assertIn(('count',1),events);self.assertFalse(control.paused.is_set())

    def test_hero_final_run_claims_shared_reward_without_reentering(self):
        cfg=config();cfg.update(catalog_id='S_f1001',bosses=4,runs=1,clear_mobs=True)
        runner=Runner(Mock(),cfg,FastControl());steps=[]
        runner.begin_ordered_list=Mock();runner.seek_ordered=Mock(return_value=('go',None))
        runner.seek=runner.seek_ordered;runner.clear_approach=Mock(return_value=True)
        runner.restore_boss_panel=Mock();runner.start_encounter=Mock(side_effect=[Mock(),None,Mock(),Mock()])
        runner.wait_for_boss=Mock();runner.collect_solo_chest=Mock()
        runner.restart_step=lambda index,step:steps.append(index)
        runner.run()
        self.assertEqual(steps,[0,1,2]);self.assertEqual(runner.wait_for_boss.call_count,3)
        runner.collect_solo_chest.assert_not_called()


if __name__=='__main__':unittest.main()
