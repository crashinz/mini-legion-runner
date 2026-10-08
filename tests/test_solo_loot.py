import unittest
from pathlib import Path
from unittest.mock import Mock,patch
from PIL import Image,ImageDraw
from legion.solo_loot import reward_action,world_chest,solo_dungeon
from legion.vision import matches
from legion.config import assets
from legion.engine import Runner,RunError

ROOT=Path(__file__).parent/'fixtures'
PANEL=(.01,.57,.46,.73)


class SoloLootTests(unittest.TestCase):
    def test_recorded_free_open_and_reward_confirmation(self):
        for stamp,expected in ((102,None),(108,'open'),(181,'confirm'),(185,None)):
            self.assertEqual(reward_action(Image.open(ROOT/f'solo-loot-{stamp}.png'))[0],expected)

    def test_open_button_without_free_label_is_never_authorized(self):
        im=Image.open(ROOT/'solo-loot-108.png').copy()
        ImageDraw.Draw(im).rectangle((315,885,465,925),fill=(223,205,181))
        self.assertEqual(reward_action(im),('not-free',None))

    def test_collectible_world_chest_not_goal_list_preview(self):
        for stamp in (102,409):
            hit=world_chest(Image.open(ROOT/f'solo-loot-{stamp}.png'),PANEL)
            self.assertIsNotNone(hit)
            self.assertLess(hit.y,750)
        for stamp in (108,181,185):
            self.assertIsNone(world_chest(Image.open(ROOT/f'solo-loot-{stamp}.png'),PANEL))

    def test_hero_and_unknown_catalogs_keep_shared_reward_flow(self):
        for key in ('f1001','f1002','f1003'):self.assertTrue(solo_dungeon({'catalog_id':key}))
        for key in ('S_f1003','','unknown'):self.assertFalse(solo_dungeon({'catalog_id':key}))

    def test_sequence_waits_for_each_screen_and_verifies_return(self):
        frames={t:Image.open(ROOT/f'solo-loot-{t}.png') for t in (102,108,181)}
        runner=object.__new__(Runner);runner.cfg={'panel':PANEL}
        runner.control=Mock();runner.emit=Mock();runner.log=Mock();runner.tap=Mock()
        runner.screen=Mock(side_effect=[frames[t] for t in (102,102,108,108,181,181,102)])
        runner.ensure_dungeon_screen=Mock();runner.visible=Mock(return_value={0:None})
        skull=matches(frames[102],Image.open(assets()/'skull.png'),PANEL,.84)[0]
        runner.row_status=Mock(return_value=('skull',skull))
        with patch('legion.engine.time.monotonic',side_effect=range(100,150)):
            runner.collect_solo_chest(0)
        self.assertEqual(runner.tap.call_count,3)
        self.assertIn('confirmation closed',runner.log.call_args.args[0])

    def test_live_boss_never_gets_a_chest_click(self):
        runner=object.__new__(Runner);runner.cfg={'panel':PANEL}
        runner.control=Mock();runner.emit=Mock();runner.tap=Mock()
        runner.screen=Mock(return_value=Image.open(ROOT/'solo-loot-102.png'))
        runner.ensure_dungeon_screen=Mock();runner.visible=Mock(return_value={0:None})
        runner.row_status=Mock(return_value=('go',None))
        with self.assertRaises(RunError):runner.collect_solo_chest(0)
        runner.tap.assert_not_called()

    def test_final_solo_run_does_not_search_for_hero_reward_chest(self):
        runner=object.__new__(Runner)
        runner.cfg={'catalog_id':'f1003','restart':[{}, {}, {}],'load_wait':12}
        runner.control=Mock();runner.recover=Mock();runner.emit=Mock();runner.log=Mock()
        runner.restart()
        runner.recover.assert_not_called();runner.control.wait.assert_not_called()

    def test_solo_repeat_retains_original_restart_step_numbers(self):
        runner=object.__new__(Runner)
        runner.cfg={'catalog_id':'f1003','restart':[{'name':str(i)} for i in range(9)],'load_wait':12}
        runner.control=Mock();runner.emit=Mock();runner.log=Mock();runner.restart_step=Mock()
        runner.recover=lambda fn:fn()
        runner.restart()
        self.assertEqual([call.args[0] for call in runner.restart_step.call_args_list],list(range(3,9)))


if __name__=='__main__':unittest.main()
