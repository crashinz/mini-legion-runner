"""A brief registration outage must not discard still-fresh mapped floor."""
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from legion.navigation import navigator_for_config
from legion.warning_scan import FlashEvidence


class RegisteredClearHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture=Path(__file__).parent/'fixtures/ed-van-clear-floor-outage.npz'
        with np.load(fixture,allow_pickle=False) as saved:
            cls.images=[Image.fromarray(row) for row in saved['rgb']]
            cls.times=saved['times'].copy();matrices=saved['matrix'].copy()
        nav=navigator_for_config(dict(avoidance_mode='Dodge',catalog_id='S_f1003'))
        cls.views=[nav.project(matrix,(5,0),cls.images[0].size,'recorded-independent-pose') for matrix in matrices]

    def observe(self,detector,index,view=True,captured=None,image=None):
        current=self.views[index] if view else None
        return detector.observe(image or self.images[index],
            self.times[index] if captured is None else captured,
            SimpleNamespace(align=lambda *args:current),floor_scan=False,ring_search=False)

    def test_recorded_warning_confirms_after_one_unmapped_capture(self):
        detector=FlashEvidence(None)
        self.assertIsNone(self.observe(detector,0));prior=detector.rim_floor[0]
        self.assertIsNone(self.observe(detector,1,view=False))
        result=self.observe(detector,2)
        self.assertIsNotNone(result,'The real warning must survive loss of the intermediate map view')
        # Independently visible floor inside the lower-left rim, away from the
        # party sprites and central target oval (see fixture provenance).
        self.assertTrue(result[866:874,416:424].all())
        self.assertEqual(detector.source_observations,(('ring',self.times[2]),))
        self.assertIs(detector.rim_floor[0],prior)
        self.assertEqual(prior[0],self.times[0])

    def test_failed_frame_preserves_only_original_source_matrix_and_pixels(self):
        detector=FlashEvidence(None);self.observe(detector,0);prior=detector.rim_floor[0]
        matrix=prior[1].copy();clear=prior[2].copy()
        self.observe(detector,1,view=False)
        self.assertEqual(len(detector.rim_floor),1)
        self.assertIs(detector.rim_floor[0],prior)
        np.testing.assert_array_equal(prior[1],matrix);np.testing.assert_array_equal(prior[2],clear)
        self.assertEqual(detector.source_observations,())

    def test_expired_or_future_clear_history_cannot_confirm_retimed_pixels(self):
        # Re-time these same pixels deliberately to test clock rejection, not
        # to claim another observed warning onset in the recording.
        for gap in (.250001,-.01):
            with self.subTest(gap=gap):
                detector=FlashEvidence(None);self.observe(detector,0)
                self.observe(detector,1,view=False,captured=self.times[0]+gap)
                self.assertEqual(len(detector.rim_floor),0)
                self.assertIsNone(self.observe(detector,2,captured=self.times[0]+.3))

    def test_retained_floor_remains_bound_to_original_map_coordinates(self):
        detector=FlashEvidence(None);self.observe(detector,0)
        at,matrix,clear=detector.rim_floor[0]
        elsewhere=matrix.copy();elsewhere[:,2]+=10000
        detector.rim_floor[0]=(at,elsewhere,clear)
        self.observe(detector,1,view=False)
        self.assertIsNone(self.observe(detector,2),
            'Screen-coincident clear pixels from another map location are not a precursor')

    def test_new_panel_still_excludes_warning_pixels(self):
        detector=FlashEvidence(None);self.observe(detector,0)
        self.observe(detector,1,view=False)
        detector.panel=(.4,.5,.75,.7)
        self.assertIsNone(self.observe(detector,2))
        self.assertFalse(detector.raw[866:874,416:424].any())

    def test_normalized_viewport_change_discards_old_sampling_geometry(self):
        detector=FlashEvidence(None);self.observe(detector,0)
        # 1387 and 1386 have equal floor-divided half heights but different
        # full-to-analysis scaling, so checking only clear.shape is insufficient.
        resized=self.images[1].resize((780,1386))
        self.observe(detector,1,view=False,image=resized)
        self.assertEqual(len(detector.rim_floor),0)
        self.assertIsNone(self.observe(detector,2))


if __name__=='__main__':unittest.main()
