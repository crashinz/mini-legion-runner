import unittest
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from legion.floor_scan import FloorEvidence


class FloorOnsetTests(unittest.TestCase):
    def setUp(self):
        self.background=np.full((180,220,3),(204,145,33),np.uint8)
        self.allowed=np.full((180,220),255,np.uint8)
        self.empty=np.zeros_like(self.allowed)
        self.patch=self.empty.copy();self.patch[70:115,80:120]=255
        self.image=self.background.copy();self.image[self.patch>0]=(202,126,34)
        self.view=SimpleNamespace(screen_to_map=np.float64([[1,0,0],[0,1,0]]))

    def observe(self,evidence,image,mask,at):
        return evidence.new_floor_flash(mask,Image.fromarray(image),self.background,
                                        self.allowed,self.allowed,self.view,at)

    def test_recent_clear_ground_allows_new_broad_flash(self):
        evidence=FloorEvidence()
        self.assertFalse(self.observe(evidence,self.background,self.empty,10).any())
        self.assertTrue(self.observe(evidence,self.image,self.patch,10.1).any())

    def test_unseen_old_or_already_coloured_ground_is_not_an_onset(self):
        for previous,gap in ((self.background,.5),(self.background,0),(self.image,.1)):
            evidence=FloorEvidence()
            self.assertFalse(self.observe(evidence,previous,self.empty,10).any())
            self.assertFalse(self.observe(evidence,self.image,self.patch,10+gap).any())
        self.assertFalse(self.observe(FloorEvidence(),self.image,self.patch,10).any())

    def test_small_patch_and_whole_screen_tint_do_not_qualify(self):
        for mask in (np.pad(np.full((15,15),255,np.uint8),((60,105),(70,135))),self.allowed):
            evidence=FloorEvidence();self.observe(evidence,self.background,self.empty,10)
            image=self.background.copy();image[mask>0]=(202,126,34)
            self.assertFalse(self.observe(evidence,image,mask,10.1).any())

    def test_clear_evidence_tracks_the_camera(self):
        evidence=FloorEvidence()
        previous=self.background.copy();previous[:]=(80,60,30)
        previous[60:125,70:130]=self.background[60:125,70:130]
        self.observe(evidence,previous,self.empty,10)
        # Camera translates 20 full-size pixels: a ten-pixel move in this feed.
        self.view=SimpleNamespace(screen_to_map=np.float64([[1,0,20],[0,1,0]]))
        mask=np.roll(self.patch,-10,axis=1)
        image=self.background.copy();image[mask>0]=(202,126,34)
        self.assertTrue(self.observe(evidence,image,mask,10.1).any())


if __name__=='__main__':unittest.main()
