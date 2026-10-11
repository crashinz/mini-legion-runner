"""Recorded quiet target-marker pixels must not become a growing warning."""
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from legion.avoidance import sector_rim_arcs, warning_regions
from legion.warning_scan import GrowingRings


FIXTURES=Path(__file__).parent/'fixtures'


class LabreganWarningProvenanceTests(unittest.TestCase):
    def recorded_quick_masks(self,name):
        tracker=GrowingRings();size=(780,1387);counts=[]
        with np.load(FIXTURES/name,allow_pickle=False) as data:
            for index in range(sum(key.startswith('rgb_') for key in data.files)):
                image=Image.fromarray(data[f'rgb_{index}'])
                rings=[];onsets=[];arcs=[]
                warning_regions(image,data[f'allowed_{index}'],data[f'background_{index}'],
                    data[f'walkable_{index}'],early=True,scale=.5,rings=rings,
                    ring_seeds=data[f'seeds_{index}'],ring_only=True,
                    ring_clear_before=data[f'clear_{index}'] if index else None,
                    ring_onsets=onsets,ring_anchor=data[f'anchor_{index}'],
                    ring_search=False,ring_arcs=arcs)
                sx,sy=size[0]/image.width,size[1]/image.height
                view=SimpleNamespace(screen_to_map=data[f'matrix_{index}'])
                mask=tracker.observe([(x*sx,y*sy,r*sx,n,run) for x,y,r,n,run in rings],
                    view,float(data[f'captured_{index}']),size,
                    cv2.resize(data[f'allowed_{index}'],size,interpolation=cv2.INTER_NEAREST),
                    data[f'anchor_{index}']*[sx,sy],
                    [(x*sx,y*sy,r*sx,arc) for x,y,r,arc in arcs])
                counts.append(int(np.count_nonzero(mask)))
        return counts

    def test_clint_target_marker_does_not_confirm_before_actual_cone(self):
        # Real quick-scan inputs at source58.0 and58.066667, before the cone
        # starts around60.1-60.7. These are pixels and registered clear-floor
        # history, not an injected circle proposal or fabricated warning mask.
        self.assertEqual(self.recorded_quick_masks('labregan-clint-target-growth.npz'),[0,0],
            'The persistent flattened target marker is not a growing floor warning')

    def test_flint_target_and_blast_trap_do_not_confirm_before_actual_circle(self):
        # Preserve every real quick observation99.0..99.4. The actual warning
        # circle begins around101-101.7, after this Blast Trap/target overlap.
        self.assertEqual(self.recorded_quick_masks('labregan-flint-target-growth.npz'),[0]*7,
            'Blast Trap changing the target outline is not a growing floor warning')

    def test_clint_quiet_target_does_not_confirm_as_a_sector(self):
        # Retain all31 actual source observations58..60, including the later
        # target pulses the original two-frame growing-circle case missed.
        # Crops restore the exact sampled pixels at their original coordinates.
        # Production proposes all sector arcs; no circle or support is injected.
        tracker=GrowingRings();counts=[]
        with np.load(FIXTURES/'labregan-clint-quiet-sectors.npz',allow_pickle=False) as data:
            width,height=map(int,data['small_size']);size=tuple(map(int,data['full_size']))
            sx,sy=size[0]/width,size[1]/height
            for index,at in enumerate(data['times']):
                x,y=map(int,data['origin'][index]);restored=[]
                for name in ('rgb','background','allowed','walkable'):
                    pixels=data[name][index]
                    canvas=np.zeros((height,width)+pixels.shape[2:],pixels.dtype)
                    canvas[y:y+pixels.shape[0],x:x+pixels.shape[1]]=pixels
                    restored.append(canvas)
                anchor=data['anchor'][index]
                arcs=sector_rim_arcs(*restored,tuple(anchor))
                mask=tracker.coherent_arcs([(x*sx,y*sy,r*sx,arc) for x,y,r,arc in arcs],
                    SimpleNamespace(screen_to_map=data['matrix'][index]),float(at),size,anchor*[sx,sy])
                counts.append(int(np.count_nonzero(mask)))
        self.assertEqual(counts,[0]*31,
            'A quiet target oval must not confirm as a directional floor warning')


if __name__=='__main__':unittest.main()
