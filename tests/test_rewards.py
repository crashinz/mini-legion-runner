"""Recorded reward crops plus explicitly synthetic quantity/layout variations."""
import unittest

from PIL import Image,ImageEnhance

from legion.rewards import read_rewards,RewardReadings
from legion.vision import normalized
from test_quests import fixture


class RewardsTests(unittest.TestCase):
    def test_recorded_frames_and_normalized_capture_sizes(self):
        for name in ('reward-items','reward-items-early'):
            im=fixture(name)
            for width in (780,900,720):
                with self.subTest(name=name,width=width):
                    frame=normalized(im.resize((width,round(im.height*width/im.width))))
                    self.assertEqual(read_rewards(frame),dict(rep=50,bound_gold=10,blue_crystals=8))

    def test_different_amounts_and_minor_ui_scales(self):
        self.assertEqual(read_rewards(fixture('reward-items-varied')),dict(rep=960,bound_gold=340,blue_crystals=27))
        im=fixture('reward-items-more')
        for scale in (.95,1,1.05):
            resized=im.resize((round(im.width*scale),round(im.height*scale)))
            canvas=Image.new('RGB',im.size,(65,60,45))
            canvas.paste(resized,(round((im.width-resized.width)/2),round((im.height-resized.height)/2)))
            self.assertEqual(read_rewards(canvas),dict(rep=75,bound_gold=25,blue_crystals=12))

    def test_icons_follow_reordered_cards_and_faction_title_is_not_required(self):
        im=fixture('reward-items');gold=im.crop((235,660,333,754));crystal=im.crop((443,660,541,754))
        im.paste(gold,(443,660));im.paste(crystal,(235,660))
        # Faction text sits above the shared reputation emblem.
        im.paste((50,100,130),(348,673,431,695))
        self.assertEqual(read_rewards(im),dict(rep=50,bound_gold=10,blue_crystals=8))

    def test_obscured_quantity_does_not_reuse_other_numbers(self):
        im=fixture('reward-items');im.paste((30,30,30),(505,720,535,744))
        self.assertEqual(read_rewards(im),dict(rep=50,bound_gold=10,blue_crystals=None))
        # A duplicate stack must remain unknown instead of counting one of two.
        im=fixture('reward-items');im.paste(im.crop((443,660,541,754)),(130,530))
        self.assertIsNone(read_rewards(im)['blue_crystals'])

    def test_empty_and_dimmed_screens_do_not_invent_rewards(self):
        self.assertEqual(read_rewards(fixture('reward')),dict.fromkeys(('rep','bound_gold','blue_crystals')))
        self.assertTrue(all(v is None for v in read_rewards(ImageEnhance.Brightness(fixture('reward-items')).enhance(.4)).values()))

    def test_two_readings_required_conflicts_clear_and_new_cycle_starts_empty(self):
        r=RewardReadings();r.observe({'blue_crystals':8});self.assertIsNone(r.totals()['blue_crystals'])
        r.observe({'blue_crystals':8});self.assertEqual(r.totals()['blue_crystals'],8)
        r.observe({'blue_crystals':12});self.assertIsNone(r.totals()['blue_crystals'])
        r.observe({'blue_crystals':12});self.assertEqual(r.totals()['blue_crystals'],12)
        r.observe({});self.assertEqual(r.totals()['blue_crystals'],12)  # Closing fade.
        self.assertIsNone(RewardReadings().totals()['blue_crystals'])


if __name__=='__main__':unittest.main()
