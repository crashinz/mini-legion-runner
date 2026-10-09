import unittest

import cv2
import numpy as np
from PIL import Image

from legion.avoidance import (AvoidanceObserver, DodgeController, hidden_warning_extent,
                              partial_floor_regions, world_mask)
from legion.navigation import MapView
from legion.warning_scan import FlashEvidence, PartialWarnings
from types import SimpleNamespace


PANEL=(0.,.575,.455,.72)


class PartialWarningTests(unittest.TestCase):
    def test_faint_yellow_floor_flash_keeps_fragments_but_rejects_shadow_and_glow(self):
        background=np.full((160,160,3),(204,145,33),np.uint8)
        allowed=np.full((160,160),255,np.uint8)
        for colour,expected in (((202,126,34),True),((182,134,41),False),
                                ((200,143,38),False),((250,215,80),False)):
            rgb=background.copy();rgb[60:105,50:90]=colour
            result=partial_floor_regions(rgb,background,allowed,allowed,scale=.5)
            self.assertEqual(bool(result.any()),expected,colour)

    def test_broad_fixed_edge_confirms_two_frames_but_not_a_shift_or_old_frame(self):
        view=SimpleNamespace(screen_to_map=np.float64([[1,0,0],[0,1,0]]))
        first=np.zeros((300,400),np.uint8);first[100:170,100:180]=255
        expanded=np.zeros_like(first);expanded[100:170,100:200]=255
        moved=np.zeros_like(first);moved[100:170,115:195]=255
        for second,gap,expected in ((expanded,.1,True),(moved,.1,False),
                                    (expanded,.01,False),(expanded,.4,False)):
            evidence=PartialWarnings()
            self.assertFalse(evidence.observe(first,view,10).any())
            self.assertEqual(bool(evidence.observe(second,view,10+gap).any()),expected)

    def test_uneven_floor_cadence_can_confirm_without_accepting_a_long_gap(self):
        view=SimpleNamespace(screen_to_map=np.float64([[1,0,0],[0,1,0]]))
        mask=np.zeros((200,300),np.uint8);mask[70:120,110:160]=255
        for times,expected in [((10,10.23,10.49),True),((10,10.1,10.5),False),((10,10,10.2),False)]:
            evidence=PartialWarnings()
            results=[bool(evidence.observe(mask,view,t).any()) for t in times]
            self.assertEqual(results,[False,False,expected])

    def test_large_moving_patch_does_not_use_the_actor_occlusion_exception(self):
        view=SimpleNamespace(screen_to_map=np.float64([[1,0,0],[0,1,0]]))
        evidence=PartialWarnings()
        for at,x in ((10,60),(10.1,80),(10.2,100)):
            mask=np.zeros((300,400),np.uint8);mask[80:180,x:x+150]=255
            self.assertFalse(evidence.observe(mask,view,at).any())

    def test_large_cone_with_a_party_shaped_hole_keeps_floor_evidence(self):
        from pathlib import Path
        from legion.avoidance import warning_regions
        data=np.load(Path(__file__).parent/'fixtures'/'sveed-cone-floor.npz')
        partials=[]
        warning_regions(Image.fromarray(data['image']),data['allowed'],data['background'],
                        data['walkable'],early=True,scale=.5,partials=partials)
        self.assertGreater(np.count_nonzero(partials[0]),1500)
        partials=[]
        warning_regions(Image.fromarray(data['background']),data['allowed'],data['background'],
                        data['walkable'],early=True,scale=.5,partials=partials)
        self.assertFalse(partials[0].any())

    def fragment(self,colour=(200,80,90)):
        background=np.full((1387,780,3),(205,190,180),np.uint8)
        rgb=background.copy()
        # A thick exposed crescent of a cone; the rest is behind an actor.
        cv2.fillConvexPoly(rgb,np.int32([[450,520],[475,530],[453,588],[439,574]]),colour)
        return rgb,background

    def test_partial_red_floor_is_retained_without_gold_shadow_or_scenery(self):
        for colour,expected in [((200,80,90),True),((240,180,40),False),
                                ((155,143,135),False),((255,245,215),False),
                                ((205,190,180),False)]:
            rgb,bg=self.fragment(colour)
            allowed=world_mask((780,1387),PANEL)
            result=partial_floor_regions(rgb,bg,allowed,allowed)
            self.assertEqual(bool(result.any()),expected,colour)

    def test_partial_evidence_still_requires_a_distinct_fresh_frame(self):
        rgb,bg=self.fragment();im=Image.fromarray(rgb)
        allowed=world_mask(im.size,PANEL)
        view=MapView(np.float64([[1,0,0],[0,1,0]]),allowed,30,0,bg)
        reference=SimpleNamespace(align=lambda *args:view)
        scanner=FlashEvidence(PANEL)
        self.assertIsNone(scanner.observe(im,10,reference))
        self.assertIsNone(scanner.observe(im,10,reference))
        self.assertIsNone(scanner.observe(im,10.1,reference))
        self.assertIsNotNone(scanner.observe(im,10.2,reference))

    def test_legacy_faint_fragment_cannot_bypass_three_frame_confirmation(self):
        bg=np.full((1387,780,3),(170,160,140),np.uint8)
        rgb=bg.copy();rgb[600:635,430:492]=(190,125,112)
        image=Image.fromarray(rgb);allowed=world_mask(image.size,PANEL)
        view=MapView(np.float64([[1,0,0],[0,1,0]]),allowed,30,0,bg)
        reference=SimpleNamespace(align=lambda *args:view)
        scanner=FlashEvidence(PANEL)
        self.assertIsNone(scanner.observe(image,10,reference))
        self.assertIsNone(scanner.observe(image,10.1,reference))
        self.assertIsNotNone(scanner.observe(image,10.2,reference))

    def test_shape_evidence_tracks_camera_and_rejects_short_or_moving_effects(self):
        def view(shift=0):
            return SimpleNamespace(screen_to_map=np.float64([[1,0,shift],[0,1,0]]))
        def patch(x):
            mask=np.zeros((200,300),np.uint8);mask[80:120,x:x+40]=255
            return mask
        evidence=PartialWarnings()
        self.assertFalse(evidence.observe(patch(100),view(),10).any())
        self.assertFalse(evidence.observe(patch(90),view(10),10.1).any())
        self.assertTrue(evidence.observe(patch(80),view(20),10.2).any())
        for times,positions in [([10,10,10.2],[100,100,100]),
                                 ([10,10.1,10.2],[100,120,140]),
                                 ([10,10.1,10.7],[100,100,100])]:
            evidence=PartialWarnings()
            for at,x in zip(times,positions):
                self.assertFalse(evidence.observe(patch(x),view(),at).any())
        evidence.observe(patch(100),None,10.8)
        self.assertEqual(evidence.history,[])

    def clipped_mask(self):
        allowed=world_mask((780,1387),PANEL)
        raw=np.zeros_like(allowed)
        raw[1012:1045,190:330]=255
        raw=cv2.bitwise_and(raw,allowed)
        return raw,allowed

    def test_actor_occlusion_can_shrink_a_patch_but_not_move_it(self):
        view=SimpleNamespace(screen_to_map=np.float64([[1,0,0],[0,1,0]]))
        evidence=PartialWarnings()
        for at,half,expected in [(10,30,False),(10.1,26,False),(10.2,16,True)]:
            mask=np.zeros((200,300),np.uint8)
            mask[100-half:100+half,150-half:150+half]=255
            self.assertEqual(bool(evidence.observe(mask,view,at).any()),expected)
        evidence=PartialWarnings()
        for at,box,expected in [(10,(80,80,140,140),False),
                                (10.1,(80,80,140,140),False),
                                (10.2,(110,100,140,140),True)]:
            mask=np.zeros((200,300),np.uint8);x,y,r,b=box;mask[y:b,x:r]=255
            self.assertEqual(bool(evidence.observe(mask,view,at).any()),expected)

    def test_confirmed_fragment_extends_only_behind_panel(self):
        raw,allowed=self.clipped_mask()
        extent=hidden_warning_extent(raw,allowed,PANEL)
        self.assertTrue(extent[850,250])
        self.assertFalse(extent[700,250])
        self.assertFalse(extent[850,500])
        self.assertFalse(extent[1100,250])
        np.testing.assert_array_equal(extent[allowed>0],raw[allowed>0])
        np.testing.assert_array_equal(hidden_warning_extent(raw,allowed,None),raw)

    def test_distant_unclipped_warning_does_not_grow_into_panel(self):
        raw,allowed=self.clipped_mask();raw[:]=0;raw[430:470,500:560]=255
        np.testing.assert_array_equal(hidden_warning_extent(raw,allowed,PANEL),raw)

    def test_clipped_warning_cannot_be_rejected_as_distant_from_party(self):
        raw,allowed=self.clipped_mask()
        image=Image.new('RGB',(780,1387),(190,185,175))
        background=np.asarray(image)
        view=MapView(np.float64([[1,0,0],[0,1,0]]),np.full_like(raw,255),30,0,background)
        observer=AvoidanceObserver(PANEL)
        plan=observer.update(image,10,fast_warning=raw,raw_warning=raw,
                             map_view=view,map_managed=True)
        self.assertTrue(observer.diagnostic['near_party'])
        self.assertIn(plan.state,('candidate','blocked'))
        # Reconstructing hazard under UI never authorizes tapping that UI.
        plan.state='candidate';plan.destination=(250,900)
        self.assertEqual(DodgeController(PANEL).points(image,plan,10,10),[])


if __name__=='__main__':unittest.main()
