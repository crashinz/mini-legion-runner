import unittest
import numpy as np
from PIL import Image
from legion.engine import Runner, RunError
from legion.config import shared_setup
from test_runner import config, fixture, FastControl, Device


class ListDevice:
    """Six unknown portraits, three visible rows, deterministic Android drag behavior."""
    def __init__(self,defeated=0,kill=True):
        self.top=3; self.defeated=defeated; self.kill=kill
        self.taps=[]; self.swipes=[]; self.drag_number=0
        rng=np.random.default_rng(918)
        self.faces=[Image.fromarray(rng.integers(25,230,(19,25,3),dtype=np.uint8)) for _ in range(6)]
        self.runner=None

    def screenshot(self):
        image=fixture('fresh')
        image.paste(Image.new('RGB',(350,210),'#4b4020'),(10,790))
        for slot,index in enumerate(range(self.top,min(6,self.top+3))):
            y=828+58*slot
            image.paste(self.faces[index],(40,y-20))
            template=self.runner.skull if index<self.defeated else self.runner.go
            cy=y if index<self.defeated else y-6.5
            image.paste(template,(round(323-template.width/2),round(cy-template.height/2)))
        return image

    def swipe(self,x1,y1,x2,y2,ms):
        self.swipes.append((y1,y2)); self.drag_number+=1
        # Deliberately ignore every fifth drag to exercise sticky scrolling.
        if self.drag_number%5==0: return
        self.top=max(0,min(3,self.top+(1 if y2<y1 else -1)))

    def tap(self,x,y):
        index=self.top+round((y+6.5-828)/58)
        if index!=self.defeated:
            raise AssertionError(f'Wrong boss clicked: {index}, expected {self.defeated}')
        self.taps.append(index)
        if self.kill: self.defeated+=1


def runner_for(device):
    cfg=config(); cfg.update(selection_mode='skull_order',bosses=6,roster=[],runs=1,
                             waits=[[1,2] for _ in range(6)])
    shared_setup(cfg)
    runner=Runner(device,cfg,FastControl())
    device.runner=runner
    return runner


class SkullOrderTests(unittest.TestCase):
    def test_already_at_top_needs_only_three_edge_checks(self):
        device=ListDevice(); device.top=0
        runner=runner_for(device); runner.begin_ordered_list()
        self.assertEqual(len(device.swipes),3)
        self.assertEqual(device.taps,[])

    def test_single_failed_up_drag_does_not_mistake_middle_for_top(self):
        device=ListDevice(); device.drag_number=4
        runner=runner_for(device); runner.begin_ordered_list()
        self.assertEqual(device.top,0)
        self.assertLessEqual(len(device.swipes),9)

    def test_actual_native_last_row_is_accepted_without_more_scrolling(self):
        device=Device([fixture('native-bottom-skulls')])
        cfg=config(); cfg.update(selection_mode='skull_order',roster=[])
        shared_setup(cfg)
        runner=Runner(device,cfg,FastControl())
        image=fixture('native-bottom-skulls')
        # Korsen's skull is at y=919; Algar is fully visible at y=978.
        runner.remember_row(image,919)
        kind,hit=runner.seek_ordered(1)
        self.assertEqual(kind,'skull'); self.assertAlmostEqual(hit.y,978,delta=1)
        self.assertEqual(device.swipes,[]); self.assertEqual(device.taps,[])

    def test_same_statuses_but_different_faces_are_list_movement(self):
        device=ListDevice(defeated=6); runner=runner_for(device)
        device.top=0; before=device.screenshot()
        device.top=1; after=device.screenshot()
        self.assertFalse(runner.rows_stationary(before,after))

    def test_six_unknown_bosses_in_order_despite_sticky_scrolls(self):
        device=ListDevice(); runner=runner_for(device); reward_steps=[]
        runner.restart=lambda:reward_steps.append(len(runner.cfg['restart']))
        runner.run()
        self.assertEqual(device.taps,list(range(6)))
        self.assertEqual(reward_steps,[3])

    def test_mid_dungeon_skulls_are_counted_without_reclicking(self):
        device=ListDevice(defeated=4); runner=runner_for(device)
        runner.restart=lambda:None
        runner.run()
        self.assertEqual(device.taps,[4,5])

    def test_new_run_relearns_rows_and_resets_count(self):
        device=ListDevice(); runner=runner_for(device); runner.cfg['runs']=2
        stages=[]
        def restart():
            stages.append(len(runner.cfg['restart']))
            device.defeated=0; device.top=2
        runner.restart=restart
        runner.run()
        self.assertEqual(device.taps,list(range(6))*2)
        self.assertEqual(stages,[9,3])

    def test_no_skull_cannot_advance_to_next_go(self):
        device=ListDevice(kill=False); runner=runner_for(device)
        runner.begin_ordered_list(); runner.seek_ordered(0)
        with self.assertRaises(RunError): runner.seek_ordered(1)
        self.assertEqual(device.taps,[])

    def test_scroll_jump_searches_back_for_previous_skull(self):
        device=ListDevice(defeated=1); runner=runner_for(device)
        runner.begin_ordered_list(); device.top=3
        device.swipes.clear()
        kind,hit=runner.seek_ordered(1)
        self.assertEqual(kind,'go'); self.assertEqual(len(runner.portraits),2)
        # At this page all three rows are Go. Recover the previously verified
        # skull above it immediately, rather than sweeping toward the bottom.
        self.assertTrue(device.swipes)
        self.assertGreater(device.swipes[0][1],device.swipes[0][0])
        self.assertTrue(all(y2>y1 for y1,y2 in device.swipes))
        self.assertEqual(device.taps,[])

    def test_native_chest_recognized_without_lowering_threshold(self):
        runner=Runner(Device([fixture('chest-native')]),config(),FastControl())
        runner.restart_step(0,runner.cfg['restart'][0])
        self.assertEqual(len(runner.adb.taps),1)

    def test_red_alert_alone_is_clicked_at_its_own_position(self):
        runner=Runner(Device([fixture('reward-alert')]),config(),FastControl())
        runner.restart_step(0,runner.cfg['restart'][0])
        x,y=runner.adb.taps[0]
        self.assertAlmostEqual(x,97.5,delta=1)
        self.assertAlmostEqual(y,636,delta=1)

    def test_native_chest_sample_does_not_match_other_menus(self):
        runner=Runner(None,config(),FastControl())
        for index in range(2,10):
            self.assertIsNone(runner.step_hit(fixture(f'step-{index}'),runner.cfg['restart'][0]))


if __name__=='__main__': unittest.main()
