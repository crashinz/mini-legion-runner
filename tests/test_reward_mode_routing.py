"""Reward orchestration: a stale catalog choice cannot force solo loot in Hero."""
import copy
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from legion.engine import Runner, Stopped
from test_runner import Device, FastControl, config


class RewardModeRoutingTests(unittest.TestCase):
    def runner(self, selected='f1004'):
        cfg=config()
        cfg.update(catalog_id=selected,bosses=2,runs=1,clear_mobs=False)
        device=Device([Image.new('RGB',(780,1387))])
        runner=Runner(device,cfg,FastControl())
        capture=runner.screen
        def source_screen():
            image=capture()
            # FastControl skips waits; explicitly advance the capture clock.
            runner.capture_started=device.index*.2
            return image
        runner.screen=source_screen
        runner.begin_ordered_list=Mock()
        runner.start_encounter=Mock(return_value=object())
        runner.wait_for_boss=Mock()
        runner.collect_solo_chest=Mock()
        runner.restart_step=Mock()
        return runner,device

    def test_hero_label_uses_floating_chest_and_never_searches_for_solo_chests(self):
        runner,device=self.runner()
        saved=copy.deepcopy(runner.cfg)
        with patch('legion.dungeon_mode.detect_dungeon_mode',return_value=('f1004','hero')) as detect:
            runner.run()
        self.assertEqual(device.index,2)
        self.assertEqual(detect.call_count,2)  # Cached outside the combat loop.
        self.assertIsNot(detect.call_args_list[0].args[0],detect.call_args_list[1].args[0])
        runner.collect_solo_chest.assert_not_called()
        self.assertEqual([c.args[0] for c in runner.restart_step.call_args_list],[0,1,2])
        self.assertEqual(runner.cfg,saved)
        self.assertFalse(device.taps or device.swipes)

    def test_explicit_normal_label_collects_each_solo_chest_despite_hero_catalog(self):
        runner,_=self.runner('S_f1004')
        with patch('legion.dungeon_mode.detect_dungeon_mode',return_value=('f1004','normal')):
            runner.run()
        self.assertEqual([c.args[0] for c in runner.collect_solo_chest.call_args_list],[0,1])
        runner.restart_step.assert_not_called()
        self.assertEqual(runner.cfg['catalog_id'],'S_f1004')

    def test_approach_defeat_also_uses_confirmed_shared_reward_flow(self):
        runner,_=self.runner()
        runner.cfg['clear_mobs']=True
        runner.seek_ordered=Mock(return_value=('go',None));runner.seek=runner.seek_ordered
        runner.approach_with_revival=Mock();runner.restore_boss_panel=Mock()
        runner.start_encounter=Mock(return_value=None)
        with patch('legion.dungeon_mode.detect_dungeon_mode',return_value=('f1004','hero')):
            runner.run()
        runner.collect_solo_chest.assert_not_called()
        self.assertEqual([c.args[0] for c in runner.restart_step.call_args_list],[0,1,2])

    def test_uncertain_or_wrong_family_labels_cannot_override_catalog(self):
        hero=('f1004','hero');normal=('f1004','normal')
        for readings in ((hero,None,hero),(hero,normal,hero),
                         (('f1005','hero'),)*3,(None,)*3):
            with self.subTest(readings=readings):
                runner,device=self.runner()
                with patch('legion.dungeon_mode.detect_dungeon_mode',side_effect=readings):
                    self.assertTrue(runner.solo_rewards(verify=True))
                self.assertFalse(getattr(runner,'reward_mode_confirmed',False))
                self.assertEqual(device.index,3)

    def test_unknown_start_retries_after_defeat_then_routes_shared_loot(self):
        runner,device=self.runner()
        with patch('legion.dungeon_mode.detect_dungeon_mode',side_effect=[None]*3+[('f1004','hero')]*2):
            runner.run()
        self.assertEqual(device.index,5)
        runner.collect_solo_chest.assert_not_called()
        self.assertEqual(runner.restart_step.call_count,3)

    def test_new_dungeon_discards_preceding_mode_and_rechecks(self):
        runner,device=self.runner('S_f1004')
        runner.cfg.update(runs=2,bosses=1)
        readings=[('f1004','hero')]*2+[('f1004','normal')]*2
        with patch('legion.dungeon_mode.detect_dungeon_mode',side_effect=readings):
            runner.run()
        self.assertEqual(device.index,4)
        runner.collect_solo_chest.assert_called_once_with(0)
        self.assertEqual([c.args[0] for c in runner.restart_step.call_args_list],list(range(9)))

    def test_stop_between_observations_cannot_authorize_a_mode_change(self):
        runner,device=self.runner()
        runner.control.wait=lambda seconds:runner.control.stop.set()
        with patch('legion.dungeon_mode.detect_dungeon_mode',return_value=('f1004','hero')):
            with self.assertRaises(Stopped):runner.verify_reward_mode()
        self.assertFalse(getattr(runner,'reward_mode_confirmed',False))
        self.assertEqual(device.index,1)

    def test_other_families_do_not_add_capture_to_existing_flow(self):
        for selected in ('f1001','S_f1002','f1003','f1005'):
            runner,device=self.runner(selected)
            with patch('legion.dungeon_mode.detect_dungeon_mode') as detect:
                runner.verify_reward_mode()
            detect.assert_not_called()
            self.assertEqual(device.index,0)


if __name__=='__main__':unittest.main()
