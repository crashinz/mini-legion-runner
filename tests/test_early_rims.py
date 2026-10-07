import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from PIL import Image, ImageDraw

from legion.avoidance import colour_distance, prepare_escape_routes
from legion.floor_scan import FloorResult
from legion.navigation import MapView
from legion.warning_scan import FlashEvidence, GrowingRings
from legion.vision import TemplateLocator


class EarlyRimTests(unittest.TestCase):
    def setUp(self):
        self.allowed=np.full((300,400),255,np.uint8)
        self.view=SimpleNamespace(screen_to_map=np.float64([[1,0,0],[0,1,0]]))

    def observe(self,detector,time,radius,support=100,x=200):
        return detector.observe([(x,150,radius,support,80)],self.view,time,(400,300),self.allowed)

    def test_strong_expanding_rim_does_not_wait_for_full_radius(self):
        detector=GrowingRings()
        self.assertFalse(self.observe(detector,10,60).any())
        self.assertTrue(self.observe(detector,10.067,80).any())

    def test_early_rim_rejects_small_bursts_weak_arcs_and_moving_centres(self):
        for radius,support,x in [(70,100,200),(80,60,200),(80,100,210)]:
            detector=GrowingRings()
            self.observe(detector,10,60,support)
            self.assertFalse(self.observe(detector,10.067,radius,support,x).any())

    def test_unchanging_target_rings_never_confirm_even_when_large(self):
        for radius in (30,65,110,150):
            detector=GrowingRings()
            for time in (10,10.067,10.133,10.2,10.4):
                self.assertFalse(self.observe(detector,time,radius).any())

    def test_quantized_radius_can_hold_one_frame_then_expand(self):
        detector=GrowingRings()
        self.assertFalse(self.observe(detector,10,60).any())
        self.assertFalse(self.observe(detector,10.067,60).any())
        self.assertTrue(self.observe(detector,10.133,75).any())

    def test_fading_rim_requires_three_expanding_observations_with_strong_history(self):
        for radii,supports,centres,expected in [
                ((68,74,84),(83,70,40),(200,200,200),True),
                ((68,74,84),(79,70,40),(200,200,200),False),
                ((68,74,84),(83,60,40),(200,200,200),False),
                ((84,84,84),(83,70,40),(200,200,200),False),
                ((68,74,84),(83,70,40),(200,200,210),False),
                ((54,60,70),(83,70,40),(200,200,200),False)]:
            detector=GrowingRings();hits=[]
            for i,(r,s,x) in enumerate(zip(radii,supports,centres)):
                hits.append(bool(self.observe(detector,10+i*.067,r,s,x).any()))
            self.assertFalse(hits[0]);self.assertFalse(hits[1])
            self.assertEqual(hits[-1],expected,(radii,supports,centres))

    def test_short_anchor_arc_needs_growth_strengthening_and_exact_centre(self):
        for x,radius,support,expected in [(200,110,75,True),(208,110,75,False),
                                         (200,95,75,False),(200,110,55,False)]:
            detector=GrowingRings()
            detector.observe([(x,150,95,45,40)],self.view,10,(400,300),self.allowed,(200,150))
            mask=detector.observe([(x,150,radius,support,40)],self.view,10.067,(400,300),self.allowed,(200,150))
            self.assertEqual(bool(mask.any()),expected,(x,radius,support))

    def test_expanding_gold_healing_dome_is_not_a_red_warning(self):
        background=np.full((1387,780,3),(190,196,201),np.uint8)
        view=MapView(self.view.screen_to_map,np.full((1387,780),255,np.uint8),30,0,background)
        reference=SimpleNamespace(align=lambda *args:view)
        for colour,expected in [((145,135,125),False),((185,110,115),True)]:
            detector=FlashEvidence(None)
            results=[]
            for t,radius in [(10,60),(10.067,75),(10.133,95)]:
                image=Image.fromarray(background.copy())
                ImageDraw.Draw(image).ellipse((390-radius,735-radius,390+radius,735+radius),outline=colour,width=8)
                results.append(detector.observe(image,t,reference) is not None)
            self.assertEqual(any(results),expected,colour)

    def test_cached_ray_geometry_still_rechecks_changed_terrain(self):
        ground=np.full((600,780),255,np.uint8);anchor=(390,300)
        points,_=prepare_escape_routes(ground,anchor,(780,600))
        self.assertGreater(len(points),0)
        ground[300,390]=0
        blocked,_=prepare_escape_routes(ground,anchor,(780,600))
        self.assertEqual(len(blocked),0)

    def test_colour_distance_cannot_wrap_unsigned_channel_errors(self):
        a=np.array([[[0,255,15],[201,20,120]]],np.uint8)
        b=np.array([[[255,0,50],[20,250,120]]],np.uint8)
        np.testing.assert_array_equal(colour_distance(a,b),np.abs(a.astype(int)-b.astype(int)).max(axis=2))

    def test_floor_result_reprojects_only_recent_registered_evidence(self):
        mask=np.zeros((300,400),np.uint8);mask[100:160,150:210]=255
        result=FloorResult(10,self.view,mask,mask,('floor',))
        shifted=SimpleNamespace(screen_to_map=np.float64([[1,0,20],[0,1,0]]))
        projected=result.project(shifted,10.2,(400,300))
        self.assertTrue(projected[1][120,135]);self.assertFalse(projected[1][120,200])
        self.assertIsNone(result.project(shifted,10.301,(400,300)))
        self.assertIsNone(result.project(shifted,9.9,(400,300)))
        self.assertIsNone(result.project(None,10.1,(400,300)))

    def test_pending_floor_work_neither_blocks_rims_nor_builds_a_backlog(self):
        image=Image.new('RGB',(780,1387),(180,180,185))
        allowed=np.full((1387,780),255,np.uint8)
        view=MapView(self.view.screen_to_map,allowed,30,0,np.asarray(image))
        executor=SimpleNamespace(submit=lambda *args:pending)
        pending=Future()
        detector=FlashEvidence(None,executor=executor)
        reference=SimpleNamespace(align=lambda *args:view)
        with patch('legion.warning_scan.warning_regions',return_value=np.zeros((693,390),np.uint8)), \
             patch.object(detector.rings,'observe',side_effect=[np.zeros_like(allowed),allowed]), \
             patch.object(executor,'submit',wraps=executor.submit) as submit:
            self.assertIsNone(detector.observe(image,10,reference))
            self.assertIsNotNone(detector.observe(image,10.067,reference))
            self.assertEqual(submit.call_count,1)
            self.assertFalse(pending.done())

    def test_failed_floor_worker_is_not_silently_ignored(self):
        image=Image.new('RGB',(780,1387),(180,180,185))
        allowed=np.full((1387,780),255,np.uint8)
        view=MapView(self.view.screen_to_map,allowed,30,0,np.asarray(image))
        detector=FlashEvidence(None,executor=SimpleNamespace(submit=lambda *a:None))
        detector.floor_future=Future();detector.floor_future.set_exception(RuntimeError('floor failed'))
        with patch('legion.warning_scan.warning_regions',return_value=np.zeros((693,390),np.uint8)):
            with self.assertRaisesRegex(RuntimeError,'floor failed'):
                detector.observe(image,10,SimpleNamespace(align=lambda *args:view))


class FreshControlTests(unittest.TestCase):
    def test_remembered_control_requires_fresh_visible_pixels_and_can_relocate(self):
        rng=np.random.default_rng(4)
        template=Image.fromarray(rng.integers(30,230,(20,24,3),dtype=np.uint8))
        locator=TemplateLocator(template,(0,0,1,1),.95,scales=(1,))
        image=Image.new('RGB',(200,160));image.paste(template,(20,30))
        self.assertIsNotNone(locator.locate(image))
        moved=Image.new('RGB',image.size);moved.paste(template,(140,100))
        self.assertGreater(locator.locate(moved).x,140)
        dimmed=Image.fromarray((np.asarray(moved)*.4).astype(np.uint8))
        self.assertIsNone(locator.locate(dimmed))
        self.assertIsNone(locator.locate(Image.new('RGB',image.size)))


if __name__=='__main__':unittest.main()
