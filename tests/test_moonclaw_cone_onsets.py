"""Real early cone frames must reach confirmation before their solid fill."""
from concurrent.futures import Future
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from legion.warning_scan import FlashEvidence, GrowingRings

FIXTURES=Path(__file__).parent/'fixtures/moonclaw-133103'

def digest(data):return hashlib.sha256(data).hexdigest()

def decode(encoded):
    data=encoded.copy()
    data[...,0]+=data[...,1];data[...,2]+=data[...,1]
    return np.cumsum(np.cumsum(data,axis=2,dtype=np.uint8),axis=0,dtype=np.uint8)

class Immediate:
    def submit(self,function,*args):
        future=Future();future.set_result(function(*args));return future

class MoonclawConeOnsetTests(unittest.TestCase):
    def check_recorded(self,name):
        meta=json.loads((FIXTURES/(name+'.json')).read_text())
        path=FIXTURES/(name+'.npz')
        self.assertEqual(digest(path.read_bytes()),meta['fixture_sha256'])
        detector=FlashEvidence(None,executor=Immediate())
        results=[]
        with np.load(path,allow_pickle=False) as data:
            images=decode(data['images']);backgrounds=decode(data['backgrounds'])
            shape=tuple(data['walkable_shape'])
            walkable=np.unpackbits(data['walkable'])[:int(np.prod(shape))].reshape(shape)*np.uint8(255)
            for i,stamp in enumerate(data['times']):
                row=meta['sources'][i]
                self.assertEqual(float(stamp),row['captured'])
                for label,values in [('image',images),('background',backgrounds),('walkable',walkable),('matrix',data['matrices'])]:
                    self.assertEqual(digest(values[i].tobytes()),row[label+'_sha256'])
                view=SimpleNamespace(background=backgrounds[i],walkable=walkable[i],screen_to_map=data['matrices'][i])
                image=Image.fromarray(images[i])
                mask=detector.observe(image,float(stamp),SimpleNamespace(align=lambda *unused:view))
                left,top,right,bottom=meta['positive_roi']['box']
                self.assertTrue(0 <= left < right <= image.width)
                self.assertTrue(0 <= top < bottom <= image.height)
                covered=mask is not None and bool(np.all(mask[top:bottom,left:right]>0))
                results.append((float(stamp),mask is not None and bool(mask.any()),covered))
        self.assertTrue(results[-1][1],f'{name}: early exposed sweep was missed')
        covered=[stamp for stamp,confirmed,roi in results if confirmed and roi]
        self.assertTrue(covered,f'{name}: the actual cone patch must be confirmed')
        self.assertLessEqual(min(covered),meta['expected_confirmation_by'])
        for stamp,confirmed,_ in results:
            if stamp<=meta['first_visible_interval'][0]:self.assertFalse(confirmed)

    def test_grom_early_sweep_before_solid_fill(self):self.check_recorded('grom')
    def test_caluso_early_sweep_before_solid_fill(self):self.check_recorded('caluso')

    def test_sector_expansion_rules_do_not_relax_circular_arc_rules(self):
        arc=np.zeros(360,bool);arc[30:70]=True
        view=SimpleNamespace(screen_to_map=np.float64([[1,0,0],[0,1,0]]))
        centre=(200,200)
        for sector in (False,True):
            detector=GrowingRings()
            detector.coherent_arcs([(200,200,100,arc)],view,1.,(400,400),centre,sector=sector)
            mask=detector.coherent_arcs([(200,200,150,arc)],view,1.1,(400,400),centre,sector=sector)
            self.assertEqual(bool(mask.any()),sector)

    def test_repeated_stale_or_translated_arcs_are_not_growth(self):
        arc=np.zeros(360,bool);arc[30:70]=True
        view=SimpleNamespace(screen_to_map=np.float64([[1,0,0],[0,1,0]]))
        for stamp,radius,shift in [(1.,150,0),(1.31,150,0),(1.1,100,0),(1.1,150,20)]:
            detector=GrowingRings()
            detector.coherent_arcs([(200,200,100,arc)],view,1.,(400,400),(200,200),sector=True)
            other=SimpleNamespace(screen_to_map=np.float64([[1,0,shift],[0,1,0]]))
            result=detector.coherent_arcs([(200,200,radius,arc)],other,stamp,(400,400),(200,200),sector=True)
            self.assertFalse(result.any(),(stamp,radius,shift))

if __name__=='__main__':unittest.main()
