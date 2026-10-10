import unittest
from unittest.mock import Mock,patch
from pathlib import Path
import numpy as np
from PIL import Image
from legion.loot_search import LootSearch,search_goal
from legion.navigation import navigator_for_config
from legion.solo_loot import world_chest

class LootSearchTests(unittest.TestCase):
 def test_live_offscreen_chest_plans_back_toward_saris(self):
  image=Image.open(Path(__file__).parent/'fixtures/saris-loot-offscreen.png')
  cfg={'catalog_id':'f1001','avoidance_mode':'Preview'}
  search=LootSearch(navigator_for_config(cfg),search_goal(cfg,2))
  self.assertIsNone(world_chest(image,None,0))
  self.assertIsNone(search.gesture(image,100))
  gesture=search.gesture(image,102.6)
  self.assertIsNotNone(gesture)
  x,y,x2,y2,ms=gesture
  self.assertLess(x2,x);self.assertGreater(y2,y)
  self.assertTrue(100<=ms<=650)
 def test_saved_fight_preferred_over_approximate_landmark(self):
  p=Mock(profile={'fight':[3200,1400]})
  np.testing.assert_equal(search_goal({'catalog_id':'f1001'},2,p),[3200,1400])
 def test_missing_map_or_dialog_cannot_move(self):
  image=Image.new('RGB',(780,1387))
  self.assertIsNone(LootSearch(None,[1,2]).gesture(image,0))
  self.assertIsNone(LootSearch(Mock(),None).gesture(image,0))
  self.assertIsNone(LootSearch(Mock(),[1,2]).gesture(image,0))
 def test_boss_still_fighting_cannot_start_loot_return(self):
  search=LootSearch(Mock(),[1,2])
  with patch('legion.loot_search.dungeon_visible',return_value=True),patch('legion.loot_search.boss_bar',return_value=True):
   self.assertIsNone(search.gesture(Mock(),0))
  search.navigator.locate.assert_not_called()

if __name__=='__main__':unittest.main()
