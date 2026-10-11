"""Broad current floor rims still need genuine, source-aged clear evidence."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from legion.avoidance import warning_rings
from legion.navigation import MapView
from legion.warning_scan import FlashEvidence


class StrongCurrentRimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(Path(__file__).parent/'fixtures/ed-van-skipped-clear-precursor.npz',allow_pickle=False) as data:
            cls.images={i:Image.fromarray(data[f'image_{i}']) for i in (0,2)}
            cls.times=data['times'].copy()
            cls.views={i:MapView(data[f'matrix_{i}'].copy(),data[f'walkable_{i}'].copy(),37,0,
                data[f'background_{i}'].copy()) for i in (0,2)}

    def observe(self,detector,index,at=None,view=None):
        return detector.observe(self.images[index],self.times[index] if at is None else at,
            SimpleNamespace(align=lambda *args:self.views[index] if view is None else view),
            floor_scan=False,ring_search=False)

    def test_real_rim_confirms_on_selected_pixels_without_skipped_frame(self):
        detector=FlashEvidence(None)
        self.assertIsNone(self.observe(detector,0))
        result=self.observe(detector,2)
        self.assertIsNotNone(result)
        # Independently annotated unoccluded floor inside the right warning rim.
        self.assertTrue(result[746:754,433:439].all())
        self.assertEqual(detector.source_observations,(('ring',self.times[2]),))
        self.assertEqual([row[0] for row in detector.rim_floor],[self.times[0],self.times[2]])
        self.assertEqual(len(detector.evidence_masks),1)
        self.assertEqual(detector.evidence_masks[0].captured,self.times[2])

    def test_current_geometry_alone_without_prior_clear_floor_is_insufficient(self):
        detector=FlashEvidence(None)
        self.assertIsNone(self.observe(detector,2))
        self.assertEqual(detector.source_observations,())

    def test_expired_duplicate_or_backwards_source_cannot_be_temporal_evidence(self):
        for gap in (.250001,0,-.01):
            with self.subTest(gap=gap):
                detector=FlashEvidence(None);self.observe(detector,0)
                self.assertIsNone(self.observe(detector,2,at=self.times[0]+gap))
                self.assertEqual(detector.source_observations,())

    def test_recent_clear_floor_must_belong_to_current_world_location(self):
        detector=FlashEvidence(None)
        wrong=replace(self.views[0],screen_to_map=self.views[0].screen_to_map.copy())
        wrong.screen_to_map[:,2]+=10000
        self.observe(detector,0,view=wrong)
        self.assertIsNone(self.observe(detector,2))

    def test_panel_exclusion_still_masks_the_current_warning(self):
        detector=FlashEvidence(None);self.observe(detector,0)
        detector.panel=(.35,.4,.7,.7)
        self.assertIsNone(self.observe(detector,2))
        self.assertFalse(detector.raw[746:754,433:439].any())

    def test_broad_actor_edge_without_clear_inner_floor_does_not_become_onset(self):
        # A controlled candidate isolates the floor predicate: a full red
        # opaque disc has broad outer-edge support but no clear inner floor.
        background=np.full((360,360,3),180,np.uint8)
        rgb=background.copy();cv2.circle(rgb,(180,180),100,(150,65,65),cv2.FILLED)
        allowed=np.full((360,360),255,np.uint8);onsets=[]
        with patch('legion.avoidance.cv2.HoughCircles',return_value=None):
            rings=warning_rings(rgb,background,allowed,allowed,np.zeros_like(allowed,bool),
                seeds=[(180,180,100)],clear_before=allowed,onsets=onsets,search=False)
        self.assertTrue(rings,'Exercise broad current geometry, not an empty proposal path')
        self.assertGreaterEqual(rings[0][3],100)
        self.assertEqual(onsets,[])

    def test_one_tiny_clear_patch_cannot_confirm_a_broad_current_ring(self):
        background=np.full((360,360,3),180,np.uint8)
        rgb=background.copy();cv2.circle(rgb,(180,180),100,(150,65,65),3)
        allowed=np.full((360,360),255,np.uint8);before=np.zeros_like(allowed)
        before[179:182,279:282]=255;onsets=[]
        with patch('legion.avoidance.cv2.HoughCircles',return_value=None):
            rings=warning_rings(rgb,background,allowed,allowed,np.zeros_like(allowed,bool),
                seeds=[(180,180,100)],clear_before=before,onsets=onsets,search=False)
        self.assertTrue(rings);self.assertGreaterEqual(rings[0][3],100)
        self.assertEqual(onsets,[])

    def test_angular_closing_cannot_turn_sparse_clear_samples_into_twenty_hits(self):
        background=np.full((360,360,3),180,np.uint8)
        rgb=background.copy();cv2.circle(rgb,(180,180),100,(150,65,65),3)
        allowed=np.full((360,360),255,np.uint8);before=np.zeros_like(allowed)
        # Four actual clear samples separated by six missing angular bins can
        # become a closed run of 22. The stronger-current branch must count
        # actual supported angular bins as well as the closed run.
        for angle in (40,47,54,61):
            x,y=np.rint(np.array((180,180))+100*np.array((np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))))).astype(int)
            before[y,x]=255
        onsets=[]
        with patch('legion.avoidance.cv2.HoughCircles',return_value=None):
            rings=warning_rings(rgb,background,allowed,allowed,np.zeros_like(allowed,bool),
                seeds=[(180,180,100)],clear_before=before,onsets=onsets,search=False)
        self.assertTrue(rings);self.assertGreaterEqual(rings[0][3],100)
        self.assertEqual(onsets,[])


if __name__=='__main__':unittest.main()
