"""Same-frame pixel reuse must not reuse shape or temporal admission."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from legion import avoidance
from legion.avoidance import RingPreparation, warning_regions
from legion.floor_scan import FloorEvidence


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


if __name__=='__main__':unittest.main()
