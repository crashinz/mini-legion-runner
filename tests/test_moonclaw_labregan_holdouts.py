"""Recorded quiet effects and first genuine warning opportunities.

The cold detector receives complete, losslessly reconstructed frames and their
original registered views. Immediate worker completion measures perception
opportunity, not asynchronous response time or successful game movement.
"""
from concurrent.futures import Future
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from legion.warning_scan import FlashEvidence


FIXTURES=Path(__file__).parent/'fixtures'/'moonclaw-labregan-holdouts'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def decode_rgb(encoded):
    """Undo lossless green-channel, horizontal and preceding-frame deltas."""
    data=encoded.copy()
    data[...,0]+=data[...,1]
    data[...,2]+=data[...,1]
    data=np.cumsum(data,axis=2,dtype=np.uint8)
    return np.cumsum(data,axis=0,dtype=np.uint8)


class ImmediateExecutor:
    def submit(self,function,*args):
        future=Future()
        future.set_result(function(*args))
        return future


class MoonclawLabreganHoldoutTests(unittest.TestCase):
    def replay(self,name):
        provenance=json.loads((FIXTURES/(name+'.json')).read_text())
        path=FIXTURES/(name+'.npz')
        self.assertEqual(digest(path.read_bytes()),provenance['fixture_sha256'])
        detector=FlashEvidence(None,executor=ImmediateExecutor())
        results=[]
        with np.load(path,allow_pickle=False) as data:
            images=decode_rgb(data['images'])
            backgrounds=decode_rgb(data['backgrounds'])
            shape=tuple(data['walkable_shape'])
            walkable=np.unpackbits(data['walkable'])[:int(np.prod(shape))].reshape(shape)*np.uint8(255)
            for index,captured in enumerate(data['times']):
                frame=provenance['frames'][index]
                values={'image':images[index],'background':backgrounds[index],
                        'walkable':walkable[index],'matrix':data['matrices'][index]}
                # Integrity checks are against source inputs, never detector outputs.
                for key,value in values.items():
                    self.assertEqual(digest(value.tobytes()),frame['input_sha256'][key],(name,index,key))
                self.assertEqual(float(captured),frame['captured'])
                view=SimpleNamespace(background=values['background'],walkable=values['walkable'],
                                     screen_to_map=values['matrix'])
                image=Image.fromarray(values['image'])
                mask=detector.observe(image,float(captured),SimpleNamespace(align=lambda *unused:view))
                if mask is None:mask=np.zeros(image.size[::-1],np.uint8)
                roi=provenance.get('positive_roi')
                covered=None
                if roi is not None and float(captured)==roi['captured']:
                    left,top,right,bottom=roi['box']
                    covered=bool(np.all(mask[top:bottom,left:right]>0))
                results.append(dict(captured=float(captured),pixels=int(np.count_nonzero(mask)),
                    sha256=digest(mask.tobytes()),roi_covered=covered,
                    observations=detector.source_observations,pieces=[dict(source=p.source,captured=p.captured,
                        pixels=int(np.count_nonzero(p.mask)),sha256=digest(p.mask.tobytes()))
                        for p in detector.evidence_masks]))
        return provenance,results

    def assert_quiet(self,name):
        _,results=self.replay(name)
        self.assertEqual([row['pixels'] for row in results],[0]*len(results),
                         f'{name}: target/Blast Trap pixels before the real cue must not authorize escape')

    def assert_first_opportunity(self,name):
        provenance,results=self.replay(name)
        confirmed=[row['captured'] for row in results if row['pixels']]
        self.assertTrue(confirmed,'The genuine warning must be detected')
        self.assertLessEqual(min(confirmed),provenance['original_first_positive'],
                             'An extra frame is not equivalent to the original genuine opportunity')
        opportunity=next(row for row in results if row['captured']==provenance['positive_roi']['captured'])
        self.assertTrue(opportunity['roi_covered'],
                        'The independently annotated visible warning region must be covered at this opportunity')
        # Earlier genuine detection and larger correct masks are allowed. Every
        # piece must still belong to an actual retained observation; projection
        # cannot invent a capture time or renew expired evidence.
        observed=set()
        for row in results:
            observed.add(row['captured'])
            if row['pixels']:
                self.assertTrue(row['pieces'],'A confirmed warning must retain its source evidence')
            stamps=[stamp for _,stamp in row['observations']]+[piece['captured'] for piece in row['pieces']]
            for stamp in stamps:
                self.assertIn(stamp,observed)
                self.assertLessEqual(row['captured']-stamp,.3)

    def test_gama_target_and_blast_trap_before_real_warning_remain_quiet(self):
        self.assert_quiet('gama')

    def test_caluso_target_and_blast_trap_before_real_warning_remain_quiet(self):
        self.assert_quiet('caluso')

    def test_rudy_target_and_blast_trap_remain_quiet_through_next_real_frame(self):
        # Include259.5333: suppressing only the first259.4667 false positive
        # previously hid another wrong-object confirmation one frame later.
        self.assert_quiet('rudy')

    def test_kesytar_first_real_circle_survives_blast_trap_overlap(self):
        self.assert_first_opportunity('kesytar')

    def test_mekgineer_first_real_partial_warning_is_not_delayed(self):
        self.assert_first_opportunity('mekgineer')


if __name__=='__main__':unittest.main()
