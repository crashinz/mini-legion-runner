import queue
import threading
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw

from legion.avoidance import AvoidanceObserver, DodgeController, world_mask
from legion.floor_scan import FloorEvidence, FloorResult
from legion.navigation import MapView
from legion.warning_scan import FastWarningScanner, FlashEvidence, WarningMemory


def mapped_scene():
    image=Image.new('RGB',(780,1387),(180,180,185))
    ground=np.full((image.height,image.width),255,np.uint8)
    view=MapView(np.float64([[1,0,0],[0,1,0]]),ground,30,0,np.asarray(image))
    return image,view


class FloorConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.image=Image.new('RGB',(200,160),(180,180,185))
        self.allowed=np.full((160,200),255,np.uint8)
        self.view=SimpleNamespace(screen_to_map=np.float64([[1,0,0],[0,1,0]]))
        self.first=np.zeros_like(self.allowed);self.first[40:100,20:80]=255
        self.both=self.first.copy();self.both[80:130,130:175]=255

    def observe(self,detector,mask,at,view=None):
        with patch('legion.floor_scan.warning_regions',return_value=mask):
            return detector.observe(self.image,self.allowed,np.asarray(self.image),self.allowed,
                                    view or self.view,at,(400,320))

    def test_floor_component_cannot_confirm_an_unrelated_new_component(self):
        detector=FloorEvidence()
        self.assertFalse(self.observe(detector,self.first,10).mask.any())
        second=self.observe(detector,self.both,10.08)
        self.assertTrue(second.mask[120,90])
        self.assertTrue(second.raw[210,300])
        self.assertFalse(second.mask[210,300])
        self.assertEqual(second.sources,('floor',))
        # The new component remains eligible on its own next distinct frame.
        self.assertTrue(self.observe(detector,self.both,10.16).mask[210,300])

    def test_floor_requires_a_distinct_recent_capture_after_camera_projection(self):
        for at,shift,expected in ((10,0,False),(10.01,0,False),(10.31,0,False),(10.08,20,True)):
            with self.subTest(at=at,shift=shift):
                detector=FloorEvidence();self.observe(detector,self.first,10)
                moved=cv2.warpAffine(self.first,np.float64([[1,0,-shift/2],[0,1,0]]),self.image.size)
                view=SimpleNamespace(screen_to_map=np.float64([[1,0,shift],[0,1,0]]))
                result=self.observe(detector,moved,at,view)
                self.assertEqual(bool(result.mask.any()),expected)

    def test_unmapped_confirmation_is_also_component_local(self):
        detector=FlashEvidence(None)
        with patch('legion.warning_scan.warning_regions',side_effect=[self.first,self.both,self.both]):
            self.assertIsNone(detector.observe(self.image,10))
            second=detector.observe(self.image,10.08)
            self.assertTrue(second[60,45]);self.assertFalse(second[105,150])
            self.assertTrue(detector.observe(self.image,10.16)[105,150])
        self.assertEqual(detector.source_observations,(('floor',10.16),))


class WarningProvenanceTests(unittest.TestCase):
    def test_projecting_and_late_results_do_not_renew_independent_evidence(self):
        memory=WarningMemory();image,view=mapped_scene()
        mask=np.zeros_like(view.walkable);mask[600:700,300:400]=255
        memory.observe(mask,view,10.16,observed_at=10.08)
        shifted=SimpleNamespace(screen_to_map=np.float64([[1,0,20],[0,1,0]]))
        moved=cv2.warpAffine(mask,np.float64([[1,0,-20],[0,1,0]]),image.size)
        memory.observe(moved,shifted,10.32,observed_at=10.08)
        self.assertEqual(memory.seen,10.08);self.assertEqual(memory.onset,10.08)
        self.assertEqual(len(memory.entries),1)
        self.assertTrue(memory.project(shifted,10.4,image.size)[650,290])
        self.assertIsNone(memory.project(shifted,11.281,image.size))
        memory.observe(moved,shifted,10.4,observed_at=10.24)
        memory.observe(moved,shifted,10.45,observed_at=10.16)
        self.assertEqual(memory.seen,10.24)
        memory.observe(moved,shifted,10.5,observed_at=11)
        self.assertEqual(memory.seen,10.24)

    def test_new_warning_cannot_keep_an_unrelated_old_footprint_alive(self):
        image,view=mapped_scene();memory=WarningMemory()
        old=np.zeros_like(view.walkable);old[600:680,200:280]=255
        new=np.zeros_like(old);new[800:880,450:530]=255
        memory.observe(old,view,10)
        memory.observe(new,view,11)
        self.assertTrue(memory.project(view,11.1,image.size)[640,240])
        for at in (12,13):memory.observe(new,view,at)
        remaining=memory.project(view,13.1,image.size)
        self.assertFalse(remaining[640,240]);self.assertTrue(remaining[840,490])
        self.assertEqual(memory.seen,13)

    def test_mixed_current_ring_and_old_floor_keep_separate_geometry_ages(self):
        image,view=mapped_scene();detector=FlashEvidence(None,executor=SimpleNamespace())
        old=np.zeros_like(view.walkable);old[600:680,200:280]=255
        new=np.zeros_like(old);new[800:880,450:530]=255
        detector.floor_result=FloorResult(10,view,old,old,('floor',))
        detector.floor_future=Future()
        with patch.object(detector.rings,'observe',return_value=new):
            combined=detector.observe(image,10.2,SimpleNamespace(align=lambda *args:view),floor_scan=False)
        self.assertTrue(combined[640,240]);self.assertTrue(combined[840,490])
        self.assertEqual(detector.source_observations,(('ring',10.2),('floor',10)))
        memory=WarningMemory()
        memory.observe(combined,view,10.2,observed_at=10.2,evidence=detector.evidence_masks)
        self.assertEqual(memory.onset,10);self.assertEqual(memory.seen,10.2)
        shifted=SimpleNamespace(screen_to_map=np.float64([[1,0,20],[0,1,0]]))
        remaining=memory.project(shifted,11.21,image.size)
        self.assertFalse(remaining[640,220]);self.assertTrue(remaining[840,470])
        self.assertIsNone(memory.project(shifted,11.401,image.size))

    def test_cropped_evidence_preserves_full_frame_camera_projection(self):
        image,view=mapped_scene();memory=WarningMemory()
        mask=np.zeros_like(view.walkable)
        cv2.fillConvexPoly(mask,np.int32([[210,605],[315,620],[270,745]]),255)
        memory.observe(mask,view,10)
        shifted=SimpleNamespace(screen_to_map=np.float64([[1.001,-.001,20],[.001,1.001,12]]))
        transform=cv2.invertAffineTransform(shifted.screen_to_map)@np.vstack((view.screen_to_map,[0,0,1]))
        expected=cv2.warpAffine(mask,transform,image.size,flags=cv2.INTER_NEAREST)
        np.testing.assert_array_equal(memory.project(shifted,10.2,image.size),expected)

    def test_early_detailed_ring_keeps_its_time_while_floor_job_is_pending(self):
        image,view=mapped_scene();detector=FlashEvidence(None,executor=SimpleNamespace())
        mask=np.zeros_like(view.walkable);mask[600:720,300:450]=255
        detector.floor.latest_rings=FloorResult(10,view,mask,mask,('ring',))
        detector.floor_future=Future()
        reference=SimpleNamespace(align=lambda *args:view)
        for at in (10.08,10.16):
            hit=detector.observe(image,at,reference,floor_scan=False)
            self.assertTrue(hit[650,350])
            self.assertEqual(detector.source_observations,(('ring',10),))
        self.assertFalse(detector.floor_future.done())

    def test_real_scanner_and_floor_worker_do_not_reconfirm_a_delayed_result(self):
        image,view=mapped_scene()
        warning=image.copy();ImageDraw.Draw(warning).rectangle((330,610,490,810),fill=(200,80,110))
        frames=queue.Queue();finished=queue.Queue();blocked=threading.Event();release=threading.Event()
        second_release=threading.Event()
        class Capture:
            def latest(self,**kwargs):
                try:return frames.get_nowait()
                except queue.Empty:return None
        scanner=FastWarningScanner(Capture(),None)
        scanner.reference=SimpleNamespace(align=lambda *args:view)
        original=scanner.detector.floor.observe
        jobs=[]
        def floor_job(*args,**kwargs):
            jobs.append(args[5])
            if len(jobs)==2:
                # Force the delayed-result case even when floor work overlaps
                # this frame's quick scan and could otherwise publish at once.
                if not second_release.wait(3):raise RuntimeError('test did not release the second floor result')
            if len(jobs)==3:
                blocked.set()
                if not release.wait(3):raise RuntimeError('test did not release the floor worker')
            result=original(*args,**kwargs);finished.put(result)
            return result
        def publish(at):
            scanner.published.clear();frames.put((warning,at))
            self.assertTrue(scanner.published.wait(2),scanner.error)
            self.assertIsNone(scanner.error)
            return scanner.latest_sample
        try:
            with patch.object(scanner.detector.floor,'observe',side_effect=floor_job):
                publish(10);self.assertEqual(finished.get(timeout=2).captured,10)
                publish(10.08);second_release.set();result=finished.get(timeout=2)
                self.assertTrue(result.mask.any());self.assertIn('floor',result.sources)
                first=publish(10.16)
                self.assertTrue(blocked.wait(2))
                self.assertTrue(first.mask.any());self.assertFalse(first.retained)
                self.assertEqual(first.warning_at,10.08)
                self.assertEqual(scanner.last_confirmation(),10.08)
                for at in (10.24,10.32):
                    sample=publish(at)
                    self.assertTrue(sample.mask.any());self.assertTrue(sample.retained)
                    self.assertIn(('floor',10.08),sample.source_observations)
                    self.assertEqual(scanner.last_confirmation(),10.08)
                self.assertEqual(scanner.stats()['confirmed_frames'],1)
                self.assertEqual(scanner.stats()['confirmation_sources']['floor'],1)
                self.assertEqual(scanner.last_warning_at,10.08)
                self.assertTrue(publish(10.4).retained)
                self.assertIsNone(publish(11.281).mask)
                self.assertEqual(jobs,[10,10.08,10.16])
        finally:
            second_release.set();release.set();scanner.close()
        self.assertIsNone(scanner.error)
        self.assertFalse(scanner.thread.is_alive())


class ManagedDangerTests(unittest.TestCase):
    def test_unconfirmed_component_cannot_expand_actionable_danger(self):
        image,view=mapped_scene();confirmed=np.zeros_like(view.walkable)
        confirmed[660:760,330:430]=255
        raw=confirmed.copy();raw[430:470,150:190]=255
        observer=AvoidanceObserver(None)
        plan=observer.update(image,10,confirmed,view,captured=10,raw_warning=raw,map_managed=True)
        self.assertIn(plan.state,('candidate','blocked'))
        self.assertTrue(plan.danger[710,380]);self.assertFalse(plan.danger[450,170])
        self.assertTrue(observer.raw_warning[450,170])
        self.assertGreater(observer.diagnostic['raw_warning_area'],observer.diagnostic['warning_area'])

    def test_far_confirmation_leaves_near_raw_component_checking(self):
        image,view=mapped_scene();confirmed=np.zeros_like(view.walkable)
        confirmed[410:450,150:190]=255
        raw=confirmed.copy();raw[680:760,350:430]=255
        observer=AvoidanceObserver(None)
        plan=observer.update(image,10,confirmed,view,captured=10,raw_warning=raw,map_managed=True)
        self.assertEqual(plan.state,'checking');self.assertIsNone(plan.destination)
        self.assertTrue(observer.raw_warning[710,390])
        self.assertFalse(plan.danger[710,390])

    def test_confirmed_panel_extent_is_still_perception_only(self):
        image,view=mapped_scene();panel=(0.,.575,.455,.72)
        allowed=world_mask(image.size,panel);confirmed=np.zeros_like(allowed)
        confirmed[810:890,364:385]=255;confirmed=cv2.bitwise_and(confirmed,allowed)
        observer=AvoidanceObserver(panel)
        plan=observer.update(image,10,confirmed,view,captured=10,raw_warning=confirmed,map_managed=True)
        self.assertIn(plan.state,('candidate','blocked'))
        self.assertTrue(plan.danger[850,250]);self.assertFalse(allowed[850,250])
        plan.state='candidate';plan.destination=(250,850)
        self.assertEqual(DodgeController(panel).points(image,plan,10,10),[])


if __name__=='__main__':unittest.main()
