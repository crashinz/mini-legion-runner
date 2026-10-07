import copy
import json
from pathlib import Path
import threading
import time
import unittest
from unittest.mock import patch

from PIL import Image, ImageEnhance

from legion.config import defaults, assets
from legion.engine import Runner, Control, Stopped, RunError
from legion.vision import Hit, matches


def config():
    cfg=defaults()
    cfg.update(json.loads((assets()/'snakebog.json').read_text(encoding='utf8')))
    cfg['avoidance_input']='Ground taps'  # Existing tests exercise the legacy mode explicitly.
    return cfg


def fixture(name):
    return Image.open(Path(__file__).parent/'fixtures'/f'{name}.png').convert('RGB')


class FastControl(Control):
    def __init__(self):
        super().__init__(); self.waits=[]
    def wait(self,seconds):
        self.waits.append(seconds); self.check()


class Device:
    def __init__(self,frames):
        self.frames=list(frames); self.index=0; self.taps=[]; self.swipes=[]
    def screenshot(self):
        im=self.frames[min(self.index,len(self.frames)-1)]
        self.index+=1
        return im.copy()
    def tap(self,x,y): self.taps.append((x,y))
    def swipe(self,*args): self.swipes.append(args)


class VisionTests(unittest.TestCase):
    def setUp(self): self.runner=Runner(None,config(),FastControl())
    def test_hidden_preview_does_not_render_and_visible_preview_is_throttled(self):
        with patch('legion.engine.draw_plan',return_value='overlay') as draw:
            self.runner.show_plan(None,None);draw.assert_not_called()
            self.runner.control.preview.set()
            with patch('legion.engine.time.monotonic',side_effect=[10,10.1,10.3]):
                for _ in range(3):self.runner.show_plan(None,None)
            self.assertEqual(draw.call_count,2)
    def test_distinct_similar_elf_portraits(self):
        self.assertEqual(set(self.runner.visible(fixture('middle'))),{2,3,4})
    def test_first_three_bosses_in_order(self):
        im=fixture('top')
        seen=self.runner.visible(im)
        self.assertEqual(list(seen),[0,1,2])
        self.assertTrue(all(self.runner.row_status(im,i,h)[0]=='skull' for i,h in seen.items()))
    def test_native_adb_capture_matches_first_boss(self):
        self.assertIn(0,self.runner.visible(fixture('native-top')))
    def test_final_living_boss(self):
        im=fixture('last-alive'); seen=self.runner.visible(im)
        self.assertEqual(self.runner.row_status(im,7,seen[7])[0],'go')
        self.assertEqual(self.runner.row_status(im,6,seen[6])[0],'skull')
    def test_final_skull_has_same_identity(self):
        im=fixture('last-dead'); seen=self.runner.visible(im)
        self.assertEqual(self.runner.row_status(im,7,seen[7])[0],'skull')
    def test_new_dungeon_go_rows(self):
        im=fixture('fresh'); seen=self.runner.visible(im)
        self.assertEqual(set(seen),{0,1,2})
        self.assertTrue(all(self.runner.row_status(im,i,h)[0]=='go' for i,h in seen.items()))
    def test_empty_screen_cannot_match(self):
        self.assertEqual(self.runner.visible(Image.new('RGB',(780,1387))),{})
    def test_dimmed_bosses_behind_dialog_are_not_targets(self):
        im=ImageEnhance.Brightness(fixture('last-alive')).enhance(.45)
        self.assertEqual(self.runner.visible(im),{})
    def test_catalog_agrees_with_video(self):
        db=json.loads((assets()/'dungeons.json').read_text(encoding='utf8'))
        dungeon=next(d for d in db['dungeons'] if d['id']=='S_f1002')
        self.assertEqual([b['name'] for b in dungeon['bosses']],self.runner.cfg['boss_names'])


class StateTests(unittest.TestCase):
    def test_recovery_keeps_retrying_same_stage_without_pausing_or_tapping(self):
        from unittest.mock import Mock
        device=Device([]);control=FastControl();runner=Runner(device,config(),control)
        work=Mock(side_effect=[RunError('DG Goal unavailable') for _ in range(15)]+['verified'])
        self.assertEqual(runner.recover(work),'verified')
        self.assertEqual(work.call_count,16)
        self.assertFalse(control.paused.is_set())
        self.assertEqual(len(control.waits),15)
        self.assertLessEqual(max(control.waits),5)
        self.assertEqual(device.taps,[])

    def test_stop_interrupts_recovery_backoff(self):
        from unittest.mock import Mock
        control=FastControl();runner=Runner(Device([]),config(),control)
        work=Mock(side_effect=RunError('missing'))
        def wait(seconds):control.stop.set();control.check()
        control.wait=wait
        with self.assertRaises(Stopped):runner.recover(work)
        self.assertEqual(work.call_count,1)

    def test_recovery_waits_through_covering_menu_then_clicks_verified_boss(self):
        from unittest.mock import Mock
        device=Device([Image.new('RGB',(780,1387)) for _ in range(6)]+[fixture('last-alive')])
        runner=Runner(device,config(),FastControl())
        runner.seek=Mock(return_value=('go',Hit(1,2,1,40,16)))
        self.assertIsNotNone(runner.recover(lambda:runner.start_encounter(7)))
        self.assertEqual(len(device.taps),1)
        self.assertGreater(device.taps[0][0],250)
        self.assertGreater(device.taps[0][1],900)
        self.assertFalse(runner.control.paused.is_set())

    def test_manual_pause_is_preserved_during_recovery(self):
        from unittest.mock import Mock
        control=Control();control.paused.set();runner=Runner(Device([]),config(),control)
        work=Mock(return_value='ready');done=[]
        thread=threading.Thread(target=lambda:done.append(runner.recover(work)))
        thread.start();time.sleep(.05)
        self.assertEqual(work.call_count,0)
        control.paused.clear();thread.join(2)
        self.assertEqual(done,['ready'])

    def test_coordinate_changes_still_require_attention(self):
        from legion.engine import SetupError
        from unittest.mock import Mock
        control=FastControl();events=[]
        def emit(kind,value):
            events.append(kind)
            if kind=='attention':control.stop.set()
        runner=Runner(Device([]),config(),control,emit)
        with self.assertRaises(Stopped):runner.recover(Mock(side_effect=SetupError('resolution changed')))
        self.assertTrue(control.paused.is_set());self.assertIn('attention',events)

    def test_encounter_reacquires_same_boss_after_list_jumps_to_top(self):
        from unittest.mock import Mock
        device=Device([fixture('top'),fixture('last-alive')])
        runner=Runner(device,config(),FastControl())
        runner.seek=Mock(return_value=('go',Hit(1,2,1,40,16)))
        hit=runner.start_encounter(7)
        self.assertIsNotNone(hit)
        self.assertEqual([call.args for call in runner.seek.call_args_list],[(7,),(7,)])
        self.assertEqual(len(device.taps),1)
        # Fresh marker coordinates, never the stale (1,2) seek result.
        self.assertGreater(device.taps[0][0],250)
        self.assertGreater(device.taps[0][1],900)
        self.assertFalse(runner.control.paused.is_set())

    def test_encounter_recheck_skips_new_skull_without_clicking(self):
        from unittest.mock import Mock
        device=Device([fixture('last-dead')])
        runner=Runner(device,config(),FastControl())
        runner.seek=Mock(return_value=('go',Hit(320,970,1,40,16)))
        self.assertIsNone(runner.start_encounter(7))
        self.assertEqual(device.taps,[])

    def test_encounter_rechecks_are_bounded_and_never_click_other_boss(self):
        from unittest.mock import Mock
        device=Device([fixture('fresh')])
        runner=Runner(device,config(),FastControl())
        runner.seek=Mock(return_value=('go',Hit(320,970,1,40,16)))
        with self.assertRaisesRegex(RunError,'4 automatic checks'):runner.start_encounter(7)
        self.assertEqual(runner.seek.call_count,4)
        self.assertEqual(device.taps,[])

    def test_encounter_stop_interrupts_automatic_recheck(self):
        from unittest.mock import Mock
        device=Device([fixture('top')]);control=FastControl()
        runner=Runner(device,config(),control)
        runner.seek=Mock(return_value=('go',Hit(320,970,1,40,16)))
        def wait(seconds): control.stop.set();control.check()
        control.wait=wait
        with self.assertRaises(Stopped):runner.start_encounter(7)
        self.assertEqual(runner.seek.call_count,1)
        self.assertEqual(device.taps,[])

    def test_partial_bottom_row_is_scrolled_fully_into_view(self):
        full=fixture('last-alive'); edge=full.copy()
        edge.paste(Image.new('RGB',(365,210)),(0,790))
        edge.paste(full.crop((0,790,365,980)),(0,810))
        device=Device([edge,edge,full,full])
        runner=Runner(device,config(),FastControl())
        kind,hit=runner.seek(7)
        self.assertEqual(kind,'go'); self.assertLessEqual(hit.y,974)
        self.assertGreaterEqual(len(device.swipes),1); self.assertEqual(device.taps,[])
    def test_full_recorded_restart_sequence_with_expired_reward(self):
        class RestartDevice(Device):
            def __init__(self):
                super().__init__([]); self.stage=0; self.reward_reads=0; self.clicked=[]
            def screenshot(self):
                if self.stage==5:
                    self.reward_reads+=1
                    if self.reward_reads>=2: self.stage=6
                if self.stage==9: return fixture('fresh')
                return fixture(f'step-{self.stage+1}')
            def tap(self,x,y):
                self.clicked.append(self.stage); self.stage+=1
        device=RestartDevice(); runner=Runner(device,config(),FastControl())
        runner.restart()
        self.assertEqual(device.clicked,[0,1,2,3,4,6,7,8]); self.assertEqual(device.stage,9)
    def test_search_recovers_after_missing_expected_row(self):
        device=Device([fixture('top'),fixture('middle'),fixture('last-alive'),fixture('last-alive')])
        runner=Runner(device,config(),FastControl())
        kind,hit=runner.seek(7)
        self.assertEqual(kind,'go'); self.assertGreater(len(device.swipes),0); self.assertEqual(device.taps,[])
    def test_no_target_does_not_tap(self):
        cfg=config(); cfg['scroll_limit']=2
        device=Device([fixture('top')])
        runner=Runner(device,cfg,FastControl())
        with self.assertRaises(RunError): runner.seek(7)
        self.assertEqual(device.taps,[])
        self.assertEqual(len(device.swipes),8)
    def test_wrong_dungeon_blocks_search(self):
        device=Device([Image.new('RGB',(780,1387))])
        with self.assertRaises(RunError): Runner(device,config(),FastControl()).seek(0)
        self.assertEqual(device.swipes,[])
    def test_random_wait_uses_this_boss_range(self):
        cfg=config(); cfg['mode']='Per-boss timers'; cfg['waits'][7]=[31,47]
        device=Device([fixture('last-dead')]); control=FastControl()
        runner=Runner(device,cfg,control)
        with patch('legion.engine.random.uniform',return_value=38.7) as choose:
            runner.wait_for_boss(7,Hit(320,970,1,40,16))
            choose.assert_called_once_with(31,47)
        self.assertEqual(control.waits[0],38.7)
    def test_timer_does_not_advance_without_skull(self):
        cfg=config(); cfg['mode']='Per-boss timers'; cfg['waits'][7]=[1,1]
        device=Device([fixture('last-alive')])
        with self.assertRaises(RunError): Runner(device,cfg,FastControl()).wait_for_boss(7,None)
        self.assertEqual(device.taps,[])
    def test_clear_reward_auto_closes_without_any_click(self):
        device=Device([fixture('step-6'),fixture('step-7')])
        runner=Runner(device,config(),FastControl())
        runner.restart_step(5,runner.cfg['restart'][5])
        self.assertEqual(device.taps,[])
    def test_clear_reward_can_skip_straight_to_lobby(self):
        device=Device([fixture('step-8')])
        runner=Runner(device,config(),FastControl())
        runner.restart_step(5,runner.cfg['restart'][5])
        runner.restart_step(6,runner.cfg['restart'][6])
        self.assertEqual(device.taps,[])
    def test_optional_step_does_not_skip_to_unknown_screen(self):
        device=Device([Image.new('RGB',(780,1387))])
        runner=Runner(device,config(),FastControl())
        with self.assertRaises(RunError): runner.restart_step(5,runner.cfg['restart'][5])
        self.assertEqual(device.taps,[])
    def test_expired_confirm_never_receives_a_stale_tap(self):
        cfg=config(); step=copy.deepcopy(cfg['restart'][5]); step['auto_wait']=False
        device=Device([fixture('step-6'),fixture('step-6'),fixture('step-7'),fixture('step-7')])
        runner=Runner(device,cfg,FastControl())
        runner.restart_step(5,step)
        self.assertEqual(device.taps,[])
    def test_restart_button_requires_stable_recognition(self):
        device=Device([fixture('step-2')])
        runner=Runner(device,config(),FastControl()); runner.restart_step(1,runner.cfg['restart'][1])
        self.assertEqual(len(device.taps),1); self.assertGreaterEqual(device.index,3)
    def test_ready_can_be_skipped_only_after_dungeon_appears(self):
        device=Device([fixture('fresh')]); runner=Runner(device,config(),FastControl())
        runner.restart_step(8,runner.cfg['restart'][8]); self.assertEqual(device.taps,[])
    def test_finite_run_claims_loot_without_extra_entry(self):
        cfg=config(); cfg['runs']=2
        runner=Runner(None,cfg,FastControl()); stages=[]; sought=[]
        runner.seek=lambda index:(sought.append(index) or ('go',Hit(320,900,1,40,16)))
        runner.tap=lambda *args:None; runner.wait_for_boss=lambda *args:None
        runner.restart=lambda:stages.append(len(runner.cfg['restart']))
        runner.run()
        self.assertEqual(sought,list(range(8))*2); self.assertEqual(stages,[9,3])
        self.assertEqual(len(runner.cfg['restart']),9)
    def test_stop_interrupts_wait_promptly(self):
        control=Control(); errors=[]
        def wait():
            try: control.wait(100)
            except Stopped: errors.append('stopped')
        worker=threading.Thread(target=wait); worker.start(); control.stop.set(); worker.join(1)
        self.assertFalse(worker.is_alive()); self.assertEqual(errors,['stopped'])
    def test_pause_blocks_then_stop_releases(self):
        control=Control(); control.paused.set(); result=[]
        def wait():
            try: control.check(); result.append('continued')
            except Stopped: result.append('stopped')
        worker=threading.Thread(target=wait); worker.start(); time.sleep(.05)
        self.assertEqual(result,[]); control.stop.set(); worker.join(1)
        self.assertEqual(result,['stopped'])


if __name__=='__main__': unittest.main()
