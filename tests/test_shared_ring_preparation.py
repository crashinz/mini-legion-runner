"""Same-frame pixel reuse must not reuse shape or temporal admission."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import cv2
import numpy as np
from PIL import Image

from legion import avoidance
from legion.avoidance import RingPreparation, warning_regions
from legion.floor_scan import FloorEvidence
from legion.warning_scan import FlashEvidence
from legion import warning_scan


FIXTURES=Path(__file__).parent/'fixtures'


class SharedRingPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(FIXTURES/'labregan-clint-target-growth.npz') as data:
            cls.data={key:data[key] for key in data.files}

    def inputs(self):
        d=self.data
        return [Image.fromarray(d['rgb_1']),d['allowed_1'].copy(),
                d['background_1'].copy(),d['walkable_1'].copy()]

    def evaluate(self,inputs,preparation=None,search=False,clear=None,scale=.5,seeds=None):
        d=self.data
        rings=[];onsets=[];strong=[];arcs=[]
        mask=warning_regions(*inputs,early=True,rings=rings,scale=scale,
            ring_seeds=d['seeds_1'] if seeds is None else seeds,ring_only=True,
            ring_clear_before=d['clear_1'] if clear is None else clear,
            ring_onsets=onsets,ring_strong_onsets=strong,ring_arcs=arcs,
            ring_anchor=tuple(d['anchor_1']),ring_search=search,ring_preparation=preparation)
        return mask,rings,onsets,strong,[(x,y,r,a.tobytes()) for x,y,r,a in arcs]

    def same(self,left,right):
        np.testing.assert_array_equal(left[0],right[0])
        self.assertEqual(left[1:],right[1:])

    def test_quick_then_wide_reuses_preparation_with_distinct_seeds(self):
        inputs=self.inputs();shared=RingPreparation(*inputs,.5)
        quick=self.evaluate(inputs)
        wide=self.evaluate(inputs,search=True,seeds=[(195,345,55)])
        with patch.object(avoidance,'prepare_ring_pixels',wraps=avoidance.prepare_ring_pixels) as prepare:
            self.same(quick,self.evaluate(inputs,shared))
            self.same(wide,self.evaluate(inputs,shared,search=True,seeds=[(195,345,55)]))
        self.assertEqual(prepare.call_count,1)
        self.assertIsNotNone(shared.box,'Exercise the recursive cropped path')

    def test_copied_image_masks_or_background_cannot_reuse_original_pixels(self):
        inputs=self.inputs();shared=RingPreparation(*inputs,.5)
        self.evaluate(inputs,shared)
        original=shared.pixels
        for index in range(4):
            changed=list(inputs);changed[index]=inputs[index].copy()
            with self.subTest(index=index),patch.object(avoidance,'prepare_ring_pixels',wraps=avoidance.prepare_ring_pixels) as prepare:
                actual=self.evaluate(changed,shared)
                self.assertEqual(prepare.call_count,1)
            self.same(actual,self.evaluate(changed))
            self.assertIs(shared.pixels,original)

    def test_scale_and_changed_crop_cannot_reuse_original_pixels(self):
        inputs=self.inputs();shared=RingPreparation(*inputs,.5)
        self.evaluate(inputs,shared)
        with patch.object(avoidance,'prepare_ring_pixels',wraps=avoidance.prepare_ring_pixels) as prepare:
            self.same(self.evaluate(inputs,shared,scale=.6),self.evaluate(inputs,scale=.6))
            self.assertEqual(prepare.call_count,2)
        inputs[1][:]=255  # Same object but a different crop must still miss.
        with patch.object(avoidance,'prepare_ring_pixels',wraps=avoidance.prepare_ring_pixels) as prepare:
            self.same(self.evaluate(inputs,shared),self.evaluate(inputs))
            self.assertEqual(prepare.call_count,2)

    def test_payload_has_no_mutable_array_or_history_alias(self):
        inputs=self.inputs();shared=RingPreparation(*inputs,.5)
        self.evaluate(inputs,shared)
        for name in ('rgb','glow','mask','agreement','gr','bl','brown','deck'):
            array=getattr(shared.pixels,name)
            self.assertFalse(array.flags.writeable,name)
            with self.assertRaises(ValueError):array.setflags(write=True)
        absent=np.zeros_like(inputs[1])
        self.same(self.evaluate(inputs,shared,clear=absent),self.evaluate(inputs,clear=absent))
        self.assertEqual(self.evaluate(inputs,shared,clear=absent)[2:4],([],[]))

    def test_ordinary_non_ring_call_does_not_consume_or_change_preparation(self):
        inputs=self.inputs();shared=RingPreparation(*inputs,.5)
        expected=warning_regions(*inputs,early=True)
        actual=warning_regions(*inputs,early=True,ring_preparation=shared)
        np.testing.assert_array_equal(actual,expected)
        self.assertIsNone(shared.pixels)

    def test_shared_hough_keeps_distinct_quick_and_wide_prefixes(self):
        image=Image.new('RGB',(120,100),(130,130,130))
        allowed=np.full((100,120),255,np.uint8)
        inputs=[image,allowed,np.asarray(image),allowed.copy()]
        shared=RingPreparation(*inputs,.5)
        proposals=np.array([[(50+i*.25,50,30) for i in range(70)]],np.float32)
        geometry=avoidance.fixed_ring_geometry.__wrapped__
        with patch.object(cv2,'HoughCircles',return_value=proposals) as hough, \
             patch.object(avoidance.fixed_ring_geometry,'__wrapped__',wraps=geometry) as sample:
            for search in (False,True):
                warning_regions(*inputs,rings=[],ring_only=True,scale=.5,
                                ring_search=search,ring_preparation=shared)
        self.assertEqual(hough.call_count,1)
        self.assertEqual(len(shared.pixels.circles),48)
        self.assertEqual([len(call.args[0]) for call in sample.call_args_list],[24,48])

    def test_real_floor_thread_reuses_only_pixel_work_and_keeps_source(self):
        inputs=self.inputs();shared=RingPreparation(*inputs,.5)
        self.evaluate(inputs,shared)
        view=SimpleNamespace(screen_to_map=self.data['matrix_1'])
        captured=float(self.data['captured_1']);size=(780,1387)
        context=(self.data['clear_1'],tuple(self.data['anchor_1']),list(self.data['seeds_1']))
        expected=FloorEvidence().search_rings(*inputs,view,captured,size,context)
        original=shared.pixels
        with ThreadPoolExecutor(max_workers=1) as executor,patch.object(avoidance,'prepare_ring_pixels',wraps=avoidance.prepare_ring_pixels) as prepare:
            actual=executor.submit(FloorEvidence().search_rings,*inputs,view,captured,size,context+(shared,)).result()
        self.assertEqual(prepare.call_count,0)
        self.assertEqual(actual.captured,captured)
        self.assertIs(actual.view,view)
        self.assertEqual(actual.sources,expected.sources)
        np.testing.assert_array_equal(actual.raw,expected.raw)
        np.testing.assert_array_equal(actual.mask,expected.mask)
        self.assertIs(shared.pixels,original)


class PendingFloorPreparationTests(unittest.TestCase):
    def scene(self, executor):
        with np.load(FIXTURES/'rudy-delivered-strong-onset.npz',allow_pickle=False) as data:
            data=dict(data)
        image=Image.fromarray(data['rgb'])
        view=SimpleNamespace(background=data['background'],walkable=data['walkable'],
                             screen_to_map=data['matrix'])
        detector=FlashEvidence(None,executor=executor)
        detector.rim_floor_size=image.size
        detector.rim_floor.extend((float(at),matrix.copy(),clear.copy()) for at,matrix,clear in
            zip(data['clear_times'],data['clear_matrices'],data['clear_masks']))
        return detector,image,view,float(data['captured'])

    def pending_floor(self, executor, detector, view, captured, size):
        # An actual worker/Future stays pending across observe's entry check.
        # Its empty result is scheduling scaffolding, not warning evidence.
        from legion.floor_scan import FloorResult
        release=threading.Event();started=threading.Event()
        def pending():
            started.set()
            if not release.wait(5):raise TimeoutError('test did not release pending floor job')
            empty=np.zeros(size[::-1],np.uint8)
            return FloorResult(captured-.1,view,empty,empty,())
        detector.floor_future=executor.submit(pending)
        self.assertTrue(started.wait(2))
        return release,detector.floor_future

    def test_job_finishing_during_quick_scan_reuses_current_pixels_in_wide_job(self):
        with ThreadPoolExecutor(max_workers=1) as executor:
            detector,image,view,captured=self.scene(executor)
            release,pending=self.pending_floor(executor,detector,view,captured,image.size)
            quick=[];wide=[];wide_preparations=[]
            original=warning_scan.warning_regions
            search=detector.floor.search_rings
            def quick_scan(*args,**kwargs):
                self.assertFalse(pending.done())
                result=original(*args,**kwargs)
                quick.append((args,kwargs['ring_preparation']))
                release.set()
                pending.result(timeout=2)
                return result
            def wide_scan(*args):
                before=prepare.call_count
                result=search(*args)
                wide_preparations.append(prepare.call_count-before)
                wide.append((args,result))
                return result
            try:
                with patch.object(warning_scan,'warning_regions',new=quick_scan), \
                     patch.object(detector.floor,'search_rings',new=wide_scan), \
                     patch.object(executor,'submit',wraps=executor.submit) as submit, \
                     patch.object(avoidance,'prepare_ring_pixels',wraps=avoidance.prepare_ring_pixels) as prepare:
                    mask=detector.observe(image,captured,SimpleNamespace(align=lambda *args:view))
                    result=detector.floor_future.result(timeout=3)
                self.assertIsNotNone(mask,'Recorded genuine compact onset remains available')
                self.assertTrue(mask[595:601,507:513].any())
                self.assertEqual(submit.call_count,1,'Only the newly free single worker receives a job')
                self.assertEqual(prepare.call_count,1)
                self.assertEqual(wide_preparations,[0])
                self.assertEqual(len(quick),1);self.assertEqual(len(wide),1)
                inputs,holder=quick[0]
                self.assertIsNotNone(holder)
                args,ring_result=wide[0]
                self.assertIs(args[-1][3],holder)
                for actual,expected in zip(args[:4],holder.inputs):self.assertIs(actual,expected)
                for actual,expected in zip(inputs[:4],holder.inputs):self.assertIs(actual,expected)
                self.assertEqual(holder.scale,.5)
                self.assertFalse(holder.pixels.rgb.flags.writeable)
                self.assertEqual(result.captured,captured)
                self.assertEqual(ring_result.captured,captured)
                self.assertIs(ring_result.view,view)
                self.assertEqual(detector.last_wide_ring_search,captured)
                self.assertEqual(detector.source_observations,(('ring',captured),))
                self.assertIsNot(detector.rings,detector.floor.rings)
                self.assertIsNot(detector.onsets,detector.floor.onsets)
                # Same exact worker arguments with independent temporal state,
                # but no shared pixels: output and source provenance must match.
                unshared=FloorEvidence().search_rings(*args[:-1],args[-1][:3])
                self.assertEqual(ring_result.sources,unshared.sources)
                np.testing.assert_array_equal(ring_result.raw,unshared.raw)
                np.testing.assert_array_equal(ring_result.mask,unshared.mask)
            finally:
                release.set()

    def test_busy_floor_job_does_not_queue_work_or_retain_unused_holders(self):
        with ThreadPoolExecutor(max_workers=1) as executor:
            detector,image,view,captured=self.scene(executor)
            release,pending=self.pending_floor(executor,detector,view,captured,image.size)
            holders=[]
            def allocate(*args):
                holder=RingPreparation(*args)
                holders.append(weakref.ref(holder))
                return holder
            try:
                with patch.object(warning_scan,'RingPreparation',new=allocate), \
                     patch.object(executor,'submit',wraps=executor.submit) as submit:
                    for offset in (0,.066667,.133333):
                        detector.observe(image,captured+offset,SimpleNamespace(align=lambda *args:view))
                        self.assertIs(detector.floor_future,pending)
                        self.assertFalse(pending.done())
                        self.assertTrue(all(reference() is None for reference in holders),
                                        'Unused current-frame preparations must not accumulate')
                submit.assert_not_called()
                self.assertEqual(len(holders),3)
                self.assertIsNone(detector.last_wide_ring_search)
                self.assertIsNone(detector.floor.latest_rings)
            finally:
                release.set()
                pending.result(timeout=2)


if __name__=='__main__':unittest.main()
