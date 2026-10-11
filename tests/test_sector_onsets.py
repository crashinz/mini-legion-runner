"""A mapped clear-to-cone transition must survive a skipped first red frame."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from legion.avoidance import sector_rim_arcs
from legion.warning_scan import FlashEvidence
from tests.test_moonclaw_cone_onsets import decode


class SectorOnsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=Path(__file__).parent/'fixtures/moonclaw-133103/grom.npz'
        with np.load(path,allow_pickle=False) as data:
            cls.images=[Image.fromarray(rgb) for rgb in decode(data['images'])]
            backgrounds=decode(data['backgrounds'])
            shape=tuple(data['walkable_shape'])
            walkable=np.unpackbits(data['walkable'])[:int(np.prod(shape))].reshape(shape)*np.uint8(255)
            cls.times=data['times'].copy()
            cls.views=[SimpleNamespace(background=backgrounds[i],walkable=walkable[i],
                screen_to_map=matrix.copy()) for i,matrix in enumerate(data['matrices'])]

    def observe(self,detector,index,captured=None,view=None,image=None):
        current=self.views[index] if view is None else view
        return detector.observe(image or self.images[index],
            float(self.times[index]) if captured is None else captured,
            SimpleNamespace(align=lambda *unused:current),floor_scan=False,ring_search=False)

    def test_recorded_clear_then_second_sweep_confirms_without_first_sweep(self):
        detector=FlashEvidence(None)
        self.assertIsNone(self.observe(detector,1))  # Actual clear source 74.4.
        prior=detector.rim_floor[0]
        mask=self.observe(detector,3)  # Actual 74.6; source 74.5 is never observed.
        self.assertIsNotNone(mask,'Skipping the first cone frame must not discard its real clear-to-red transition')
        # RGB-reviewed exposed warning floor; same ROI as fixture provenance.
        self.assertTrue(mask[858:864,416:422].all())
        self.assertEqual(detector.source_observations,(('ring',float(self.times[3])),))
        self.assertIs(detector.rim_floor[0],prior)
        self.assertEqual(prior[0],float(self.times[1]))
        self.assertEqual([row[0] for row in detector.sectors.arc_history],[float(self.times[3])])

    def test_absent_expired_duplicate_or_future_clear_source_does_not_confirm(self):
        detector=FlashEvidence(None)
        self.assertIsNone(self.observe(detector,3))
        for gap in (.250001,.0,-.01):
            with self.subTest(gap=gap):
                detector=FlashEvidence(None);self.observe(detector,1)
                self.assertIsNone(self.observe(detector,3,captured=float(self.times[1])+gap))

    def test_screen_coincident_clear_from_other_world_location_cannot_confirm(self):
        detector=FlashEvidence(None);self.observe(detector,1)
        at,matrix,clear=detector.rim_floor[0]
        elsewhere=matrix.copy();elsewhere[:,2]+=10000
        detector.rim_floor[0]=(at,elsewhere,clear)
        self.assertIsNone(self.observe(detector,3))

    def test_current_panel_exclusion_and_viewport_change_discard_corroboration(self):
        detector=FlashEvidence(None);self.observe(detector,1)
        detector.panel=(.0,.4,1.,.8)
        self.assertIsNone(self.observe(detector,3))
        detector=FlashEvidence(None);self.observe(detector,1)
        other=self.images[3].resize((780,1386))
        self.assertIsNone(self.observe(detector,3,image=other))


class SectorSampleIdentityTests(unittest.TestCase):
    def sample(self,new_angles,*,same_offset=True,outer_clear=True,support_angles=None,radius=120):
        # Isolate pixel identity from circle fitting: each angle has three
        # distinct rim samples and two distinct outer-floor samples. Only the
        # middle rim pixel turns red; the other two remain ordinary floor.
        rgb=np.full((20,126,3),150,np.uint8)
        background=rgb.copy();allowed=np.full(rgb.shape[:2],255,np.uint8)
        indices=np.arange(360*7).reshape(360,7)
        current=np.arange(40) if support_angles is None else np.asarray(support_angles)
        rgb.reshape(-1,3)[indices[current,1]]=(220,20,30)
        if not outer_clear:rgb.reshape(-1,3)[indices[current,3]]=0
        prior=np.zeros_like(allowed)
        prior.ravel()[indices[np.asarray(new_angles),1 if same_offset else 0]]=255
        def geometry(candidates,*args):
            samples=np.repeat(indices[None],len(candidates),axis=0)
            valid=np.zeros_like(samples,dtype=bool)
            winner=next(i for i,(_,_,candidate_radius) in enumerate(candidates) if candidate_radius==radius)
            valid[winner,current,:5]=True
            return np.asarray(candidates),samples,valid
        onsets=[]
        with patch('legion.avoidance.fixed_ring_geometry',side_effect=geometry):
            arcs=sector_rim_arcs(rgb,background,allowed,allowed,(60,10),scale=1,
                                 clear_before=prior,onsets=onsets)
        return arcs,onsets

    def test_neighboring_clear_offset_cannot_confirm_a_static_red_pixel(self):
        arcs,onsets=self.sample(np.arange(40),same_offset=False)
        self.assertEqual(len(arcs),1)
        self.assertEqual(onsets,[])
        self.assertEqual(len(self.sample(np.arange(40))[1]),1)

    def test_raw_support_fraction_and_unbroken_run_are_both_required(self):
        for angles in (np.arange(19),np.arange(23),np.r_[0:12,20:32]):
            with self.subTest(angles=angles):
                self.assertEqual(self.sample(angles)[1],[])
        self.assertEqual(len(self.sample(np.arange(24))[1]),1)

    def test_raw_minimum_is_independent_of_current_support_fraction(self):
        self.assertEqual(self.sample(np.arange(19),support_angles=np.arange(25))[1],[])
        self.assertEqual(len(self.sample(np.arange(20),support_angles=np.arange(25))[1]),1)

    def test_fresh_sector_minimum_does_not_lower_growth_proposal_minimum(self):
        self.assertEqual(self.sample(np.arange(24),support_angles=np.arange(24)),([],[]))
        arcs,onsets=self.sample(np.arange(20),support_angles=np.arange(25))
        self.assertEqual(arcs,[],'A fresh onset must not create a weak growth proposal')
        self.assertEqual(len(onsets),1)
        self.assertEqual(len(self.sample(np.arange(24),support_angles=np.arange(30))[0]),1)
        self.assertEqual(self.sample(np.arange(96),support_angles=np.arange(96)),([],[]))

    def test_contiguous_minimum_is_independent_of_total_fresh_support(self):
        self.assertEqual(self.sample(np.r_[0:17,25:28],support_angles=np.arange(30))[1],[])
        self.assertEqual(len(self.sample(np.r_[0:18,25:27],support_angles=np.arange(30))[1]),1)

    def test_weak_onset_requires_distant_rim_but_strong_small_rim_remains(self):
        for radius,expected in ((105,False),(110,True)):
            with self.subTest(radius=radius):
                _,onsets=self.sample(np.arange(20),support_angles=np.arange(25),radius=radius)
                self.assertEqual(bool(onsets),expected)
        self.assertEqual(len(self.sample(np.arange(34),radius=90)[1]),1)
        self.assertEqual(self.sample(np.arange(34),radius=85)[1],[])

    def test_contiguous_new_arc_can_wrap_across_zero_degrees(self):
        angles=np.r_[350:360,0:25]
        self.assertEqual(len(self.sample(angles,support_angles=angles)[1]),1)

    def test_current_clear_outer_floor_remains_required(self):
        arcs,onsets=self.sample(np.arange(40),outer_clear=False)
        self.assertEqual(arcs,[])
        self.assertEqual(onsets,[])


class SparseSectorOnsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(Path(__file__).parent/'fixtures/moonclaw-133103/grom-sparse-first-sweep.npz',allow_pickle=False) as data:
            cls.images=[Image.fromarray(rgb) for rgb in decode(data['images'])]
            background=decode(data['backgrounds']);shape=tuple(data['walkable_shape'])
            walkable=np.unpackbits(data['walkable'])[:int(np.prod(shape))].reshape(shape)*np.uint8(255)
            cls.times=data['times'].copy()
            cls.views=[SimpleNamespace(background=background[i],walkable=walkable[i],
                screen_to_map=matrix.copy()) for i,matrix in enumerate(data['matrices'])]

    def observe(self,detector,index,captured=None,view=None):
        return detector.observe(self.images[index],float(self.times[index]) if captured is None else captured,
            SimpleNamespace(align=lambda *unused:self.views[index] if view is None else view),
            floor_scan=False,ring_search=False)

    def test_actual_sparse_first_sweep_covers_visible_warning_floor(self):
        detector=FlashEvidence(None)
        self.assertIsNone(self.observe(detector,0))
        old=detector.rim_floor[0]
        mask=self.observe(detector,1)
        self.assertIsNotNone(mask,'The original 74.4 to 74.533333 transition must survive missed intermediate frames')
        self.assertTrue(mask[834:838,412:420].all())
        self.assertEqual(detector.source_observations,(('ring',float(self.times[1])),))
        self.assertIs(detector.rim_floor[0],old)
        self.assertEqual(old[0],float(self.times[0]))
        self.assertEqual(detector.sectors.arc_history,[],'The 27-bin onset is not an ordinary growth proposal')

    def test_sparse_onset_keeps_source_age_and_map_location_requirements(self):
        self.assertIsNone(self.observe(FlashEvidence(None),1))
        for gap in (.250001,0,-.01):
            with self.subTest(gap=gap):
                detector=FlashEvidence(None);self.observe(detector,0)
                self.assertIsNone(self.observe(detector,1,captured=float(self.times[0])+gap))
        detector=FlashEvidence(None);self.observe(detector,0)
        at,matrix,pixels=detector.rim_floor[0];elsewhere=matrix.copy();elsewhere[:,2]+=10000
        detector.rim_floor[0]=(at,elsewhere,pixels)
        self.assertIsNone(self.observe(detector,1))


class RecordedSectorSlashTests(unittest.TestCase):
    def test_recorded_zarcal_slash_cannot_use_weak_close_onset(self):
        with np.load(Path(__file__).parent/'fixtures/zarcal-weak-sector-slash.npz',allow_pickle=False) as data:
            onsets=[]
            arcs=sector_rim_arcs(data['rgb'],data['background'],data['allowed'],data['walkable'],
                tuple(data['anchor']),clear_before=data['clear_before'],onsets=onsets)
        self.assertEqual(arcs,[],'The 26-bin slash is not an ordinary sector growth proposal')
        self.assertEqual(onsets,[],'A radius90 attack slash must not use the weaker distant-sector onset')


if __name__=='__main__':unittest.main()
