"""Health-bar recognition keeps signed colour boundaries with uint8 pixels."""
import unittest

import numpy as np
from PIL import Image

from legion.avoidance import party_positions


class PartyPixelArithmeticTests(unittest.TestCase):
    def scene(self,colour):
        pixels=np.full((420,260,3),120,np.uint8)
        pixels[97:106,96:161]=20
        pixels[100:103,96:161]=colour
        return Image.fromarray(pixels),np.full((420,260),255,np.uint8)

    def test_positive_thresholds_and_unsigned_underflow_through_actual_bar(self):
        # Each strip has a real width/height and dark border. Colour is the
        # only varying evidence; saturated subtraction must not invent green.
        cases=[((110,156,120),True),((111,156,120),False),
               ((110,156,121),False),((0,155,0),False),
               ((220,180,110),False),((110,180,220),False),
               ((209,255,219),True),((210,255,219),False),
               ((209,255,220),False),((255,156,0),False)]
        for colour,expected in cases:
            with self.subTest(colour=colour):
                image,allowed=self.scene(colour)
                actual=party_positions(image,allowed,(128,271))
                self.assertEqual(actual,((128,271),) if expected else ())

    def test_rgb_rgba_palette_and_luminance_conversion_keep_their_pixels(self):
        image,allowed=self.scene((50,220,70))
        expected=((128,271),)
        for source in (image,image.convert('RGBA'),image.convert('P',palette=Image.Palette.ADAPTIVE)):
            with self.subTest(mode=source.mode):
                self.assertEqual(party_positions(source,allowed,(128,271)),expected)
        self.assertEqual(party_positions(image.convert('L'),allowed,(128,271)),())

    def test_crop_keeps_coordinates_and_hud_mask_can_remove_bar(self):
        image,allowed=self.scene((50,220,70))
        allowed[:80]=0;allowed[320:]=0;allowed[:,:70]=0;allowed[:,180:]=0
        self.assertEqual(party_positions(image,allowed,(128,271)),((128,271),))
        # Removing the health strip cannot be restored by the colour fast path.
        allowed[98:106]=0
        self.assertEqual(party_positions(image,allowed,(128,271)),())

    def test_dark_border_and_distance_remain_independent_requirements(self):
        image,allowed=self.scene((50,220,70))
        self.assertEqual(party_positions(image,allowed,(128,271),max_distance=1),((128,271),))
        self.assertEqual(party_positions(image,allowed,(128,273),max_distance=2),())
        pixels=np.asarray(image).copy();pixels[97:100,96:161]=120;pixels[103:106,96:161]=120
        self.assertEqual(party_positions(Image.fromarray(pixels),allowed,(128,271)),())


if __name__=='__main__':unittest.main()
