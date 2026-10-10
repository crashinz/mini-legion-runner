import time
import unittest
from unittest.mock import patch
from PIL import Image

import cv2
import numpy as np

from legion.navigation import MapNavigator, registration_mask, sparse_scenery


class SceneryRecoveryTests(unittest.TestCase):
    def test_dense_scenery_does_not_expand_every_patch_search_across_the_viewport(self):
        gray=cv2.cvtColor(self.colour,cv2.COLOR_RGB2GRAY)
        self.assertFalse(sparse_scenery(gray,self.mask))
        original=cv2.matchTemplate;searched=[]
        def match(region,template,*args,**kwargs):
            searched.append(region.shape[:2]);return original(region,template,*args,**kwargs)
        with patch('legion.navigation.cv2.matchTemplate',side_effect=match):
            self.assertIsNotNone(self.nav.match_scenery(gray,self.mask,faint=True))
        self.assertTrue(searched)
        self.assertLessEqual(max(max(shape) for shape in searched),133)

    def test_texture_outside_the_registration_mask_does_not_change_recovery_budget(self):
        gray=cv2.cvtColor(self.colour,cv2.COLOR_RGB2GRAY)
        gray[self.mask>0]=80
        self.assertTrue(sparse_scenery(gray,self.mask))
        self.assertFalse(sparse_scenery(gray,np.zeros_like(self.mask)))

    def test_recorded_ragmar_arena_entry_recovers_beyond_normal_patch_window(self):
        from pathlib import Path
        from legion.config import assets
        image=Image.open(Path(__file__).parent/'fixtures/ragmar-arena-shift.png')
        nav=MapNavigator(assets()/'navigation/rageabyss.npz')
        # Verified approach transform; entering the arena moves the scenery
        # about 200px before the next usable reference. Visible minimap: (26,44).
        nav.hint=np.float64([[.9618821758782022,-.000939313780025673,1157.9099340515984],
                            [.000939313780025673,.9618821758782022,1764.6507418699207]])
        nav.hint_at=time.monotonic()
        gray=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY)
        mask=registration_mask(image.size,None,image)
        self.assertIsNone(nav.match_scenery(gray,mask))
        recovered=nav.match_scenery(gray,mask,faint=True)
        self.assertIsNotNone(recovered)
        self.assertGreaterEqual(recovered[1][0],20)  # Keep the agreeing patches; reject the bad match.
        np.testing.assert_allclose(recovered[0]@np.array([390,735,1])/60,[26.5,44.5],atol=.25)
        nav.hint_at=time.monotonic()
        self.assertIsNone(nav.match_scenery(np.zeros_like(gray),mask,faint=True))


    def test_delayed_map_search_recovers_the_recorded_310_pixel_entry_shift(self):
        from pathlib import Path
        from legion.config import assets
        image=Image.open(Path(__file__).parent/'fixtures/ragmar-arena-long-shift.png')
        nav=MapNavigator(assets()/'navigation/rageabyss.npz')
        nav.hint=np.float64([[.9615111138507514,-.0007890350714014121,1129.4509623974993],
                            [.0007890350714014121,.9615111138507514,1663.9199691459507]])
        nav.hint_at=time.monotonic()
        panel=(.01282051282051282,.5695746214852199,.46153846153846156,.7209805335255948)
        gray=cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2GRAY)
        mask=registration_mask(image.size,panel,image)
        self.assertIsNone(nav.match_scenery(gray,mask))
        recovered=nav.match_scenery(gray,mask,faint=True)
        self.assertIsNotNone(recovered);self.assertGreaterEqual(recovered[1][0],12)
        np.testing.assert_allclose(recovered[0]@np.array([390,735,1])/60,[26.5,44.5],atol=.25)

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
