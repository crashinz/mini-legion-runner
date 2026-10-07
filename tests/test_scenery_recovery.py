import time
import unittest
from unittest.mock import patch
from PIL import Image

import cv2
import numpy as np

from legion.navigation import MapNavigator, registration_mask


class SceneryRecoveryTests(unittest.TestCase):
    def test_refresh_is_attempted_while_optical_track_is_still_usable(self):
        self.nav.tracking_at=10
        tracked=(np.float64([[1,0,0],[0,1,0]]),(30,0.))
        with patch('legion.navigation.time.monotonic',return_value=11.1), \
                patch.object(self.nav,'track',return_value=tracked), \
                patch.object(self.nav,'match_scenery',return_value=None) as refresh, \
                patch.object(self.nav,'project',return_value='tracked-view'):
            self.assertEqual(self.nav.locate(Image.fromarray(self.colour),None),'tracked-view')
            refresh.assert_called_once()

    def setUp(self):
        self.size=(780,1387)
        rng=np.random.default_rng(73)
        noise=rng.integers(35,220,(1387,780),dtype=np.uint8)
        gray=cv2.GaussianBlur(noise,(5,5),0)
        self.colour=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
        self.nav=object.__new__(MapNavigator)
        self.nav.colour=self.colour
        self.nav.world_size=np.array(self.size)
        self.nav.hint=np.float64([[1,0,0],[0,1,0]])
        self.nav.hint_at=time.monotonic()
        self.nav.tracking=None
        self.mask=registration_mask(self.size,None)

    def recover(self,image):
        return self.nav.match_scenery(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),self.mask)

    def test_distributed_scenery_recovers_translation_despite_foreground_occlusion(self):
        moved=cv2.warpAffine(self.colour,np.float32([[1,0,28],[0,1,-18]]),self.size)
        moved[520:830,250:530]=[220,50,30]
        result=self.recover(moved)
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result[0],[[1,0,-28],[0,1,18]],atol=.8)
        self.assertGreaterEqual(len(self.nav.tracking[1]),12)

    def test_stale_hint_blank_scene_and_zoom_change_cannot_reuse_a_pose(self):
        with patch('legion.navigation.time.monotonic',return_value=self.nav.hint_at+3.01):
            self.assertIsNone(self.recover(self.colour))
        for frame in (np.zeros_like(self.colour),
                      cv2.warpAffine(self.colour,cv2.getRotationMatrix2D((390,693),0,1.06),self.size)):
            self.assertIsNone(self.recover(frame))
        np.testing.assert_array_equal(self.nav.hint,[[1,0,0],[0,1,0]])

    def test_few_matching_patches_cannot_authorize_a_different_scene(self):
        altered=np.zeros_like(self.colour)
        for x,y in ((180,320),(490,360),(220,880),(510,980)):
            altered[y-40:y+40,x-40:x+40]=self.colour[y-40:y+40,x-40:x+40]
        self.assertIsNone(self.recover(altered))

    def test_repeating_texture_has_no_unique_map_anchor(self):
        xx,yy=np.meshgrid(np.arange(780),np.arange(1387))
        tiles=(((xx//12+yy//12)%2)*160+40).astype(np.uint8)
        self.nav.colour=cv2.cvtColor(tiles,cv2.COLOR_GRAY2RGB)
        moved=cv2.warpAffine(self.nav.colour,np.float32([[1,0,24],[0,1,24]]),self.size)
        self.assertIsNone(self.recover(moved))
