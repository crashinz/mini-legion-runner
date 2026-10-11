"""Keep ordinary rings, partial arcs and first-onset output stable on recordings."""
from pathlib import Path
import unittest

import numpy as np

from legion.avoidance import warning_rings


FIXTURES=Path(__file__).parent/'fixtures'


def scan(name,clear=True):
    with np.load(FIXTURES/(name+'.npz'),allow_pickle=False) as d:
        onsets=[];arcs=[]
        before=d['clear'] if clear else np.zeros_like(d['clear'])
        anchor=d['anchor'] if 'anchor' in d else np.array((156,204.29))
        rings=warning_rings(d['rgb'],d['background'],d['allowed'],d['walkable'],d['glow'],
            float(d['scale']),d['seeds'],before,onsets,anchor,False,arcs)
    return rings,onsets,arcs


class RecordedRingOutputTests(unittest.TestCase):
    def test_no_possible_onset_keeps_ordinary_ring(self):
        # This first short arc has no onset-qualified geometry, but its ordinary
        # ring must survive for later expansion tracking.
        rings,onsets,arcs=scan('eldrin-short-arc-start')
        self.assertEqual(onsets,[])
        self.assertEqual(arcs,[])
        np.testing.assert_allclose(rings,[(212.245361,315.754181,38.049671,57,39)],rtol=0,atol=1e-5)

    def test_no_possible_onset_keeps_anchored_arc(self):
        rings,onsets,arcs=scan('algar-broken-arc-start')
        self.assertEqual(rings,[])
        self.assertEqual(onsets,[])
        self.assertEqual(len(arcs),1)
        x,y,radius,arc=arcs[0]
        np.testing.assert_allclose((x,y,radius),(149,149.29,45),rtol=0,atol=1e-5)
        # Golden angular support from the recorded first rim. The next frame
        # needs these separated pieces even though this frame is not an onset.
        expected=np.zeros(360,bool)
        for low,high in ((0,10),(66,70),(229,235),(328,331),(347,360)):
            expected[low:high]=True
        np.testing.assert_array_equal(arc,expected)

    def test_minimum_centered_radius_still_requires_recent_clear_floor(self):
        # Exactly 55px full-size radius uses the centred shortcut's weaker new
        # support threshold; it must still require recent clear floor.
        for clear,expected in ((True,[(156,204.29,27.5)]),(False,[])):
            with self.subTest(clear=clear):
                _,onsets,_=scan('saris-small-rim',clear)
                if expected:
                    np.testing.assert_allclose(onsets,expected,rtol=0,atol=1e-5)
                else:self.assertEqual(onsets,[])

    def test_nonadjacent_candidate_rows_keep_original_onset_order(self):
        # Multiple real fits are interspersed with rejected search proposals.
        # Keep original candidate indices through fresh-support and ambiguity
        # checks; compacting the full array changes output.
        _,onsets,_=scan('ed-first-partial-fast')
        np.testing.assert_allclose(onsets,[
            (182.25,183.75,44.95),(174.75,191.25,35.65),
            (183.75,186.75,45.5),(180.75,182.25,44.45),
            (185.25,179.25,50),(174.75,191.25,36.5),
        ],rtol=0,atol=1e-5)


if __name__=='__main__':unittest.main()
