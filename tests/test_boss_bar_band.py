from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from legion import combat_panel


class BossBarBandTests(unittest.TestCase):
    def recorded_hud(self):
        with Image.open(Path(__file__).parent/'fixtures/ed-van-oct8-hud.png') as sheet:
            image=Image.new('RGB',(780,1387),(100,100,100))
            image.paste(sheet.crop((0,0,780,120)),(0,90))
        return image

    def test_normalized_capture_reads_only_hud_band_without_mutating_pixels(self):
        image=self.recorded_hud();before=image.tobytes();sizes=[]
        original=np.asarray
        def observe(value,*args,**kwargs):
            if isinstance(value,Image.Image):sizes.append(value.size)
            return original(value,*args,**kwargs)
        with patch.object(combat_panel.np,'asarray',side_effect=observe):
            self.assertTrue(combat_panel.boss_bar(image))
        self.assertIn((780,round(image.height*.115)+80),sizes)
        self.assertNotIn(image.size,sizes)
        self.assertEqual(image.tobytes(),before)

    def test_floor_pixels_below_band_cannot_supply_or_remove_hud_evidence(self):
        image=self.recorded_hud()
        for color in ((0,0,0),(255,255,255),(210,170,80)):
            changed=image.copy()
            ImageDraw.Draw(changed).rectangle((0,round(image.height*.115)+80,779,1386),fill=color)
            self.assertTrue(combat_panel.boss_bar(changed))
            # The actual percentage remains necessary despite any floor fill.
            ImageDraw.Draw(changed).rectangle((265,156,325,187),fill=(210,170,80))
            self.assertFalse(combat_panel.boss_bar(changed))

    def test_crest_at_bottom_of_search_still_reads_its_entire_bar(self):
        for height in (1385,1387,1601):
            image=Image.new('RGB',(780,height),(100,100,100))
            crest=combat_panel.template('boss-frame')
            y=round(height*.115)-crest.height
            image.paste(crest,(50,y))
            image.paste(combat_panel.template('boss-percent'),(293,y+50))
            draw=ImageDraw.Draw(image)
            draw.rectangle((110,y+46,520,y+48),fill=(0,0,0))
            draw.rectangle((110,y+71,520,y+74),fill=(0,0,0))
            with self.subTest(height=height):self.assertTrue(combat_panel.boss_bar(image))

    def test_non_rgb_and_non_normalized_inputs_keep_convert_then_resize_order(self):
        base=self.recorded_hud()
        for mode in ('RGB','RGBA','L','P'):
            for width in (390,780,1560):
                image=base.resize((width,round(base.height*width/base.width))).convert(mode)
                canonical=image.convert('RGB')
                if canonical.width!=780:
                    canonical=canonical.resize((780,round(canonical.height*780/canonical.width)))
                with self.subTest(mode=mode,width=width):
                    self.assertEqual(combat_panel.boss_bar(image),combat_panel.boss_bar(canonical))


if __name__=='__main__':unittest.main()
