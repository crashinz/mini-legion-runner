import threading
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw

from legion.floor_scan import FloorResult
from legion.navigation import MapView
from legion.warning_scan import FlashEvidence, warning_observation_mask


def scene():
    image=Image.new('RGB',(780,1387),(180,180,185))
    ground=np.full((image.height,image.width),255,np.uint8)
    view=MapView(np.float64([[1,0,0],[0,1,0]]),ground,30,0,np.asarray(image))
    return image,view


class WorkerHandoffTests(unittest.TestCase):
    def test_detailed_rim_finished_during_quick_scan_is_consumed_same_frame(self):
        image,view=scene();mask=np.zeros_like(view.walkable)
        mask[600:720,300:450]=255
        begin=threading.Event();ready=threading.Event();finish=threading.Event()
        with ThreadPoolExecutor(max_workers=1) as executor:
            detector=FlashEvidence(None,executor=executor)
            result=FloorResult(10,view,mask,mask,('ring',))
            def worker():
                if not begin.wait(2):raise RuntimeError('quick scan did not begin')
                detector.floor.latest_rings=result;ready.set()
                if not finish.wait(2):raise RuntimeError('floor work was not released')
                return result
            detector.floor_future=executor.submit(worker)
            def quick(*args,**kwargs):
                begin.set();self.assertTrue(ready.wait(1))
                return np.zeros((args[0].height,args[0].width),np.uint8)
            try:
                with patch('legion.warning_scan.warning_regions',side_effect=quick):
                    reference=SimpleNamespace(align=lambda *args:view)
                    hit=detector.observe(image,10.08,reference,floor_scan=False)
                    self.assertIsNotNone(hit)
                    self.assertTrue(hit[650,350])
                    self.assertFalse(detector.floor_future.done())
                    self.assertEqual(detector.source_observations,(('ring',10),))
                    self.assertEqual([(p.source,p.captured) for p in detector.evidence_masks],
                                     [('wide-ring',10)])
                    # Reading the completed rim later cannot renew its capture time.
                    self.assertIsNone(detector.observe(image,10.301,reference,floor_scan=False))
                    self.assertEqual(detector.source_observations,())
            finally:
                begin.set();finish.set()

    def test_nonwide_floor_worker_overlaps_quick_scan_without_duplicate_submission(self):
        image,view=scene();warning=image.copy()
        ImageDraw.Draw(warning).rectangle((330,610,490,810),fill=(200,80,110))
        allowed=warning_observation_mask(image.size,None)
        size=(image.width//2,image.height//2)
        small=lambda data:cv2.resize(data,size,interpolation=cv2.INTER_NEAREST)
        finish=threading.Event()
        with ThreadPoolExecutor(max_workers=1) as executor:
            detector=FlashEvidence(None,executor=executor)
            detector.last_wide_ring_search=10
            # Establish the first independent floor observation using the real detector.
            first=detector.floor.observe(Image.fromarray(small(np.asarray(warning))),
                small(allowed),small(view.background),small(view.walkable),view,10,image.size)
            self.assertTrue(first.raw.any());self.assertFalse(first.mask.any())
            original=detector.floor.observe
            def worker(*args):
                if not finish.wait(2):raise RuntimeError('quick scan did not release floor work')
                return original(*args)
            def quick(*args,**kwargs):
                self.assertIsNotNone(detector.floor_future,'floor work must start before quick scanning')
                finish.set();detector.floor_future.result(timeout=1)
                return np.zeros((args[0].height,args[0].width),np.uint8)
            try:
                with patch.object(detector.floor,'observe',side_effect=worker) as floor_job:
                    with patch('legion.warning_scan.warning_regions',side_effect=quick):
                        hit=detector.observe(warning,10.08,SimpleNamespace(align=lambda *args:view))
                    self.assertIsNotNone(hit);self.assertTrue(hit[700,400])
                    self.assertIn(('floor',10.08),detector.source_observations)
                    floor_job.assert_called_once()
                    self.assertEqual(floor_job.call_args.args[5],10.08)
                    self.assertIsNone(floor_job.call_args.args[-1])
                    self.assertIsNone(detector.floor_future)
                    self.assertEqual(detector.last_wide_ring_search,10)
            finally:
                finish.set()

    def test_wide_search_keeps_current_frame_seed_order_and_single_pending_job(self):
        image,view=scene();order=[];submitted=[]
        def submit(function,*args):
            order.append('floor');submitted.append(args)
            return Future()
        detector=FlashEvidence(None,executor=SimpleNamespace(submit=submit))
        def quick(*args,**kwargs):
            order.append('quick')
            return np.zeros((args[0].height,args[0].width),np.uint8)
        with patch('legion.warning_scan.warning_regions',side_effect=quick):
            reference=SimpleNamespace(align=lambda *args:view)
            self.assertIsNone(detector.observe(image,10,reference))
            self.assertEqual(order,['quick','floor'])
            self.assertIsNotNone(submitted[0][-1])
            self.assertEqual(detector.last_wide_ring_search,10)
            detector.observe(image,10.08,reference)
        self.assertEqual(len(submitted),1)


if __name__=='__main__':unittest.main()
