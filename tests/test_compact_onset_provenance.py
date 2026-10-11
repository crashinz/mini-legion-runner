"""Compact first-rim evidence must belong to the independently located centre."""
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from legion.avoidance import warning_rings
from legion.floor_scan import FloorEvidence
from legion.navigation import MapView
from legion.warning_scan import RimOnsets


FIXTURES=Path(__file__).parent/'fixtures'


class CompactOnsetProvenanceTests(unittest.TestCase):
    def test_recorded_zarcal_attack_cannot_use_compact_character_onset(self):
        # Recording 2026-10-10 132134, source 137.466667, quiet tail.
        # The real wide detector fits a 62.98px actor/attack circle 21px from
        # the character anchor. The old 40px shortcut promoted 12453 pixels on
        # this single observation, then the recorded-route planner escaped.
        with np.load(FIXTURES/'zarcal-compact-attack-onset.npz',allow_pickle=False) as d:
            image=Image.fromarray(d['rgb'].astype(np.uint8))
            size=(image.width*2,image.height*2)
            background=cv2.resize(d['background'],size,interpolation=cv2.INTER_NEAREST)
            walkable=cv2.resize(d['walkable'],size,interpolation=cv2.INTER_NEAREST)
            view=MapView(np.eye(2,3),walkable,40,0,background)
            worker=FloorEvidence()
            result=worker.search_rings(image,d['allowed'],d['background'],d['walkable'],
                view,137.466667,size,(d['clear'],d['anchor'],d['seeds']))
        self.assertTrue(worker.onsets.history,'Exercise the actual compact proposal, not empty detection')
        self.assertTrue(any(60<=radius<=66 for _,_,radius in worker.onsets.history))
        self.assertFalse(result.mask.any(),'An actor arc near the anchor is not a character-centred warning')

    def test_recorded_small_saris_rim_keeps_immediate_character_confirmation(self):
        with np.load(FIXTURES/'saris-small-rim.npz',allow_pickle=False) as d:
            onsets=[]
            anchor=np.array((156,204.29))
            warning_rings(d['rgb'],d['background'],d['allowed'],d['walkable'],d['glow'],
                float(d['scale']),d['seeds'],d['clear'],onsets,anchor)
            self.assertTrue(onsets)
            size=(d['rgb'].shape[1]*2,d['rgb'].shape[0]*2)
            view=SimpleNamespace(screen_to_map=np.eye(2,3),
                background=cv2.resize(d['background'],size,interpolation=cv2.INTER_NEAREST))
            hit=RimOnsets().observe([(x*2,y*2,r*2) for x,y,r in onsets],view,10,size,anchor*2)
        self.assertTrue(hit.any())

    def test_recorded_positive_wide_worker_preserves_compact_and_offset_rims(self):
        # The wide worker runs only about twice a second. Preserve its first
        # positive observation here; waiting for a second one is not equivalent.
        for name in ('saris-small-rim','algar-small-rim','sareal-first-rim',
                     'ed-van-first-rim','ed-first-partial-fast','harrfka-first-partial-fast'):
            with self.subTest(fixture=name),np.load(FIXTURES/(name+'.npz'),allow_pickle=False) as d:
                image=Image.fromarray(d['rgb'].astype(np.uint8))
                size=(image.width*2,image.height*2)
                background=cv2.resize(d['background'],size,interpolation=cv2.INTER_NEAREST)
                walkable=cv2.resize(d['walkable'],size,interpolation=cv2.INTER_NEAREST)
                view=MapView(np.eye(2,3),walkable,40,0,background)
                anchor=d['anchor'] if 'anchor' in d else np.array((156,204.29))
                result=FloorEvidence().search_rings(image,d['allowed'],d['background'],d['walkable'],
                    view,10,size,(d['clear'],anchor,d['seeds']))
                self.assertTrue(result.mask.any())

    def test_compact_offcentre_rim_requires_a_distinct_supporting_observation(self):
        view=SimpleNamespace(screen_to_map=np.eye(2,3));anchor=np.array((390,735))
        for offset,expected in ((0,True),(3,True),(4,False),(21,False)):
            tracker=RimOnsets();proposal=[(390+offset,735,63)]
            first=tracker.observe(proposal,view,10,(780,1387),anchor)
            self.assertEqual(bool(first.any()),expected,offset)
            if not expected:
                self.assertFalse(tracker.observe(proposal,view,10,(780,1387),anchor).any())
                self.assertTrue(tracker.observe(proposal,view,10.067,(780,1387),anchor).any())


if __name__=='__main__':unittest.main()
