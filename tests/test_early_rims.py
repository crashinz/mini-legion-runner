import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from legion.avoidance import colour_distance, prepare_escape_routes, warning_rings, target_marker_pixels, warning_regions
from legion.floor_scan import FloorResult, remove_target_ovals
from legion.navigation import MapView
from legion.warning_scan import FlashEvidence, GrowingRings, RimOnsets
from legion.vision import TemplateLocator


class EarlyRimTests(unittest.TestCase):
    def test_ragmar_follower_rim_is_confirmed_before_fill_without_floor_worker(self):
        # The mage's first faint rim is left of the old leader-only scan.
        # Keep the floor worker pending: the fast rim path must find it itself.
        with np.load(Path(__file__).parent/'fixtures/ragmar-follower-rim.npz',allow_pickle=False) as fixture:
            data=dict(fixture)
            for step,offset in ((1,0),(2,0),(2,1)):
                detector=FlashEvidence(tuple(data['panel']),executor=SimpleNamespace(submit=lambda *args:Future()))
                hits=[]
                for i in range(offset,len(data['times']),step):
                    at=data['times'][i]
                    view=MapView(data['matrix'][i],data['walkable'][i],40,0,data['background'][i])
                    hit=detector.observe(Image.fromarray(data['rgb'][i]),float(at),SimpleNamespace(align=lambda *args:view))
                    if hit is not None and hit[585,180]:hits.append(float(at))
                self.assertTrue(hits,(step,offset))
                self.assertGreaterEqual(min(hits),364.39)  # preceding actor effects are not this rim
                self.assertLessEqual(min(hits),364.9)  # circle fills around 366.0, with alternate sampled frames missing

    def test_recorded_cone_leadin_confirms_before_fill_but_attack_stroke_does_not(self):
        for name,expected in [('thalion-cone-leadin',True),('thalion-attack-stroke',False)]:
            detector=FlashEvidence(None);hits=[]
            with np.load(Path(__file__).parent/f'fixtures/{name}.npz',allow_pickle=False) as data:
                for i,at in enumerate(data['times']):
                    view=MapView(data['matrix'][i],data['walkable'][i],40,0,data['background'][i])
                    reference=SimpleNamespace(align=lambda *args:view)
                    hit=detector.observe(Image.fromarray(data['rgb'][i]),float(at),reference)
                    hits.append(hit is not None and bool(hit.any()))
            self.assertEqual(any(hits),expected,(name,hits))

    def test_offcentre_onsets_need_another_fresh_registered_observation(self):
        view=SimpleNamespace(screen_to_map=np.eye(2,3));anchor=(390,735)
        for second,at,expected in [((420,630,105),10.1,True),((440,630,105),10.1,False),
                                   ((420,630,105),10.3,False),((420,630,105),10,False)]:
            tracker=RimOnsets()
            self.assertFalse(tracker.observe([(420,630,100)],view,10,(780,1387),anchor).any())
            self.assertEqual(bool(tracker.observe([second],view,at,(780,1387),anchor).any()),expected)
        tracker=RimOnsets()
        self.assertTrue(tracker.observe([(390,735,100)],view,10,(780,1387),anchor).any())
        for colour,expected in [((233,161,31),True),((210,200,180),False)]:
            tracker=RimOnsets()
            floor=SimpleNamespace(screen_to_map=np.eye(2,3),background=np.full((1387,780,3),colour,np.uint8))
            self.assertEqual(bool(tracker.observe([(420,630,100)],floor,10,(780,1387),anchor).any()),expected)

    def test_recorded_broken_algar_rim_needs_matching_expansion(self):
        tracker=GrowingRings();view=SimpleNamespace(screen_to_map=np.eye(2,3));hits=[]
        for name,at in [('start',10.),('expanded',10.133)]:
            with np.load(Path(__file__).parent/f'fixtures/algar-broken-arc-{name}.npz',allow_pickle=False) as d:
                arcs=[]
                warning_rings(d['rgb'],d['background'],d['allowed'],d['walkable'],d['glow'],
                              float(d['scale']),d['seeds'],d['clear'],[],d['anchor'],False,arcs)
                self.assertEqual(len(arcs),1)
                full=[(x*2,y*2,r*2,arc) for x,y,r,arc in arcs]
                hits.append(bool(tracker.coherent_arcs(full,view,at,(780,1387),d['anchor']*2).any()))
        self.assertEqual(hits,[False,True])

    def test_broken_rim_needs_separated_pieces_and_stronger_later_arc(self):
        view=SimpleNamespace(screen_to_map=np.eye(2,3));old=np.zeros(360,bool)
        old[0:17]=True;old[65:70]=True;old[220:230]=True
        expanded=np.zeros(360,bool);expanded[0:80]=True
        for before,after,radius,expected in [(old,expanded,115,True),(old,expanded,90,False),
                (old,old,115,False),(old,np.roll(expanded,90),115,False),
                (np.roll(old,25),expanded,115,False)]:
            tracker=GrowingRings();tracker.coherent_arcs([(390,735,90,before)],view,10,(780,1387),(390,735))
            hit=tracker.coherent_arcs([(390,735,radius,after)],view,10.133,(780,1387),(390,735))
            self.assertEqual(bool(hit.any()),expected)

    def test_recorded_occluded_rims_are_found_in_party_scan_with_fresh_floor(self):
        # First-pulse crops, before solid fill. Their centres are away from the
        # fixed character anchor; these used to depend on the slower wide scan.
        for boss in ('ed','vexis','harrfka'):
            with np.load(Path(__file__).parent/f'fixtures/{boss}-first-partial-fast.npz',allow_pickle=False) as d:
                for clear,expected in [(d['clear'],True),(np.zeros_like(d['clear']),False)]:
                    onsets=[]
                    warning_rings(d['rgb'],d['background'],d['allowed'],d['walkable'],d['glow'],
                                  float(d['scale']),d['seeds'],clear,onsets,d['anchor'],False)
                    self.assertEqual(bool(onsets),expected,boss)

    def test_recorded_short_arc_confirms_only_with_matching_outward_geometry(self):
        tracker=GrowingRings();view=SimpleNamespace(screen_to_map=np.eye(2,3))
        hits=[]
        for name,at in [('start',10.),('expanded',10.133)]:
            with np.load(Path(__file__).parent/f'fixtures/eldrin-short-arc-{name}.npz',allow_pickle=False) as d:
                arcs=[]
                warning_rings(d['rgb'],d['background'],d['allowed'],d['walkable'],d['glow'],
                              float(d['scale']),d['seeds'],d['clear'],[],(156,204.29),True,arcs)
            self.assertTrue(arcs)
            arcs=[(x*2,y*2,r*2,arc) for x,y,r,arc in arcs]
            hits.append(bool(tracker.coherent_arcs(arcs,view,at,(780,1387),(312,408.58)).any()))
        self.assertEqual(hits,[False,True])

    def test_short_arc_needs_shared_angles_growth_freshness_and_fixed_centre(self):
        view=SimpleNamespace(screen_to_map=np.eye(2,3))
        arc=np.zeros(360,bool);arc[30:80]=True
        for radius,at,centre,shift,expected in [(125,10.133,(390,735),0,True),
                (110,10.067,(390,735),0,True),(109,10.067,(390,735),0,False),
                (110,10.133,(390,735),0,False),(110,10.03,(390,735),0,False),
                (105,10.133,(390,735),0,False),(125,10.4,(390,735),0,False),
                (125,10.133,(394,735),0,False),(125,10.133,(390,735),90,False)]:
            tracker=GrowingRings()
            self.assertFalse(tracker.coherent_arcs([(390,735,105,arc)],view,10,(780,1387),(390,735)).any())
            hit=tracker.coherent_arcs([(*centre,radius,np.roll(arc,shift))],view,at,(780,1387),(390,735))
            self.assertEqual(bool(hit.any()),expected,(radius,at,centre,shift))

    def test_light_rim_scan_confirms_fresh_floor_without_a_full_circle_search(self):
        background=np.full((1387,780,3),(233,161,31),np.uint8)
        view=MapView(np.float64([[1,0,0],[0,1,0]]),np.full((1387,780),255,np.uint8),30,0,background)
        reference=SimpleNamespace(align=lambda *args:view)
        image=Image.fromarray(background);warning=image.copy()
        ImageDraw.Draw(warning).arc((285,630,495,840),0,180,fill=(165,69,8),width=4)
        detector=FlashEvidence(None)
        with patch('legion.avoidance.cv2.HoughCircles',return_value=None):
            self.assertIsNone(detector.observe(image,10,reference,floor_scan=False,ring_search=False))
            self.assertIsNotNone(detector.observe(warning,10.067,reference,floor_scan=False,ring_search=False))

    def test_light_arc_fit_finds_warning_away_from_main_character(self):
        background=np.full((1387,780,3),(233,161,31),np.uint8)
        view=MapView(np.eye(2,3),np.full((1387,780),255,np.uint8),30,0,background)
        reference=SimpleNamespace(align=lambda *args:view)
        plain=Image.fromarray(background)
        warning=plain.copy()
        ImageDraw.Draw(warning).arc((180,720,350,890),0,190,fill=(165,69,8),width=4)
        detector=FlashEvidence(None)
        detector.observe(plain,10,reference,floor_scan=False,ring_search=False)
        hit=detector.observe(warning,10.067,reference,floor_scan=False,ring_search=False)
        self.assertIsNotNone(hit)
        self.assertTrue(hit[805,265])

    def test_small_saris_rim_requires_the_independent_character_centre(self):
        with np.load(Path(__file__).parent/'fixtures/saris-small-rim.npz',allow_pickle=False) as d:
            for anchor,expected in [((156,204.29),True),((176,204.29),False),(None,False)]:
                onsets=[]
                warning_rings(d['rgb'],d['background'],d['allowed'],d['walkable'],d['glow'],
                              float(d['scale']),d['seeds'],d['clear'],onsets,anchor)
                self.assertEqual(bool(onsets),expected,anchor)

    def test_character_centre_does_not_authorize_recorded_target_or_actor_arcs(self):
        for filename in ('kaelthar-occluded-target.npz','vexis-actor-arc.npz',
                         'vexis-actor-arc-moving.npz','rage-target-halo.npz','ed-van-target-ellipse.npz'):
            with np.load(Path(__file__).parent/'fixtures'/filename,allow_pickle=False) as d:
                args=(d['rgb'],d['background'],d['allowed'],d['walkable'],d['glow'],
                      float(d['scale']),d['seeds'],d['clear'])
                proposals=warning_rings(*args)
                anchors=[row[:2] for row in proposals]+[row[:2] for row in d['seeds']]
                for anchor in anchors or [np.array(d['allowed'].shape[::-1])/2]:
                    for search in (True,False):
                        onsets=[];warning_rings(*args,onsets,anchor,search)
                        self.assertEqual(onsets,[],(filename,search))

    def test_recorded_algar_combat_effect_is_not_fast_filled_area_evidence(self):
        for filename in ('algar-red-effect.npz','algar-tiny-fragment.npz'):
            with np.load(Path(__file__).parent/'fixtures'/filename,allow_pickle=False) as d:
                parts=[]
                raw=warning_regions(Image.fromarray(d['rgb'].astype(np.uint8)),d['allowed'],d['background'],
                                    d['walkable'],early=True,scale=.5,partials=parts)
            self.assertFalse(raw.any(),filename)
            if filename=='algar-tiny-fragment.npz':self.assertFalse(any(p.any() for p in parts))

    def test_recorded_compact_target_fill_is_removed_but_warning_remains(self):
        for kind,expected in [('target',False),('warning',True)]:
            with np.load(Path(__file__).parent/'fixtures'/f'rage-floor-{kind}.npz',allow_pickle=False) as data:
                image=Image.new('RGB',(780,1387))
                image.paste(Image.fromarray(data['rgb']),(150,450))
                mask=np.zeros((1387,780),np.uint8)
                h,w=data['mask'].shape;mask[450:450+h,150:150+w]=data['mask']
            self.assertEqual(bool(remove_target_ovals(mask,image).any()),expected,kind)

    def test_target_filter_preserves_thin_rims_and_large_fills(self):
        for kind in ('thin-rim','large-fill'):
            image=Image.new('RGB',(780,1387));mask=np.zeros((1387,780),np.uint8)
            import cv2
            cv2.ellipse(mask,(390,650),(160,125),0,0,360,255,3 if kind=='thin-rim' else -1)
            rgb=np.asarray(image).copy();rgb[mask>0]=(185,40,45)
            self.assertTrue(np.array_equal(remove_target_ovals(mask,Image.fromarray(rgb)),mask))

    def test_target_marker_exclusion_requires_a_small_filled_oval(self):
        for kind,expected in [('marker',True),('arc',False),('large-fill',False)]:
            image=Image.new('RGB',(400,320),(233,161,31));draw=ImageDraw.Draw(image)
            if kind=='marker':draw.ellipse((140,150,260,210),fill=(185,50,45))
            elif kind=='arc':draw.arc((100,80,300,280),0,180,fill=(185,50,45),width=3)
            else:draw.ellipse((80,40,320,280),fill=(185,50,45))
            self.assertEqual(bool(target_marker_pixels(np.asarray(image,dtype=np.float32)).any()),expected,kind)

    def test_recorded_target_ellipse_cannot_be_a_new_large_warning_rim(self):
        with np.load(Path(__file__).parent/'fixtures'/'ed-van-target-ellipse.npz',allow_pickle=False) as d:
            onsets=[]
            warning_rings(d['rgb'],d['background'],d['allowed'],d['walkable'],d['glow'],
                          float(d['scale']),d['seeds'],d['clear'],onsets)
        self.assertEqual(onsets,[])

    def test_recorded_rage_target_cannot_propose_expanding_warning_circles(self):
        for filename in ('rage-target-rings.npz','rage-target-halo.npz','kaelthar-occluded-target.npz'):
            with np.load(Path(__file__).parent/'fixtures'/filename,allow_pickle=False) as d:
                onsets=[]
                rings=warning_rings(d['rgb'],d['background'],d['allowed'],d['walkable'],d['glow'],
                                    float(d['scale']),d['seeds'],d['clear'],onsets)
            if filename=='kaelthar-occluded-target.npz':
                self.assertFalse(any(x>130 and y>140 for x,y,*_ in rings),filename)
            else:self.assertEqual(rings,[],filename)
            self.assertEqual(onsets,[],filename)

    def test_recorded_first_deck_rim_is_recognized_before_the_90_pixel_radius(self):
        with np.load(Path(__file__).parent/'fixtures'/'ed-van-first-rim.npz',allow_pickle=False) as d:
            onsets=[]
            warning_rings(d['rgb'],d['background'],d['allowed'],d['walkable'],d['glow'],
                          float(d['scale']),d['seeds'],d['clear'],onsets)
        self.assertTrue(any(40<=radius<45 for x,y,radius in onsets))

    def test_new_rim_onsets_require_floor_not_an_opaque_character_arc(self):
        for filename,expected in [('vexis-actor-arc.npz',False),('vexis-actor-arc-moving.npz',False),
                                  ('algar-opaque-arc.npz',False),
                                  ('sareal-first-rim.npz',True),('algar-small-rim.npz',True)]:
            with np.load(Path(__file__).parent/'fixtures'/filename,allow_pickle=False) as d:
                onsets=[]
                warning_rings(d['rgb'],d['background'],d['allowed'],d['walkable'],d['glow'],
                              float(d['scale']),d['seeds'],d['clear'],onsets,(156,204.29))
            self.assertEqual(bool(onsets),expected,filename)

    def test_occluded_first_rim_cannot_use_unseen_or_stale_floor(self):
        with np.load(Path(__file__).parent/'fixtures'/'vexis-first-partial-rim.npz',allow_pickle=False) as d:
            for clear in (None,np.zeros_like(d['clear'])):
                onsets=[]
                warning_rings(d['rgb'],d['background'],d['allowed'],d['walkable'],d['glow'],
                              float(d['scale']),d['seeds'],clear,onsets)
                self.assertEqual(onsets,[])

    def test_new_rim_needs_recent_visible_clear_floor_at_the_same_map_position(self):
        background=np.full((1387,780,3),(233,161,31),np.uint8)
        walkable=np.full((1387,780),255,np.uint8)
        view=MapView(np.float64([[1,0,0],[0,1,0]]),walkable,30,0,background)
        reference=SimpleNamespace(align=lambda *args:view)
        plain=Image.fromarray(background.copy())
        for colour,radius,gap,expected in [((165,69,8),105,.067,True),
                                         ((178,142,33),105,.067,False),
                                         ((165,69,8),60,.067,True),
                                         ((165,69,8),25,.067,False),
                                         ((165,69,8),105,.3,False)]:
            warning=plain.copy()
            ImageDraw.Draw(warning).arc((390-radius,735-radius,390+radius,735+radius),0,180,fill=colour,width=4)
            detector=FlashEvidence(None)
            detector.observe(plain,10,reference,floor_scan=False)
            hit=detector.observe(warning,10+gap,reference,floor_scan=False)
            self.assertEqual(hit is not None,expected,(colour,radius,gap))
        detector=FlashEvidence(None)
        detector.observe(warning,10,reference,floor_scan=False)
        self.assertIsNone(detector.observe(warning,10.067,reference,floor_scan=False))

    def test_intermediate_unmapped_frame_does_not_use_unregistered_floor_confirmation(self):
        detector=FlashEvidence(None)
        for at in (1.,1.067,1.133):
            self.assertIsNone(detector.observe(Image.new('RGB',(780,1387),(200,80,110)),at,floor_scan=False))
        self.assertFalse(detector.map_aligned)

    def test_faint_intermediate_frame_does_not_erase_recent_clear_floor(self):
        background=np.full((1387,780,3),(233,161,31),np.uint8)
        view=MapView(np.float64([[1,0,0],[0,1,0]]),np.full((1387,780),255,np.uint8),30,0,background)
        reference=SimpleNamespace(align=lambda *args:view)
        plain=Image.fromarray(background)
        faint=Image.fromarray((background*.7).astype(np.uint8))
        warning=plain.copy()
        ImageDraw.Draw(warning).arc((285,630,495,840),0,180,fill=(165,69,8),width=4)
        for gap,expected in ((.1,True),(.3,False)):
            detector=FlashEvidence(None)
            detector.observe(plain,10,reference,floor_scan=False)
            detector.observe(faint,10+gap/2,reference,floor_scan=False)
            self.assertEqual(detector.observe(warning,10+gap,reference,floor_scan=False) is not None,expected)

    def setUp(self):
        self.allowed=np.full((300,400),255,np.uint8)
        self.view=SimpleNamespace(screen_to_map=np.float64([[1,0,0],[0,1,0]]))

    def observe(self,detector,time,radius,support=100,x=200):
        return detector.observe([(x,150,radius,support,80)],self.view,time,(400,300),self.allowed)

    def test_strong_expanding_rim_does_not_wait_for_full_radius(self):
        detector=GrowingRings()
        self.assertFalse(self.observe(detector,10,60).any())
        self.assertTrue(self.observe(detector,10.067,80).any())

    def test_early_rim_rejects_small_bursts_weak_arcs_and_moving_centres(self):
        for radius,support,x in [(70,100,200),(80,60,200),(80,100,210)]:
            detector=GrowingRings()
            self.observe(detector,10,60,support)
            self.assertFalse(self.observe(detector,10.067,radius,support,x).any())

    def test_unchanging_target_rings_never_confirm_even_when_large(self):
        for radius in (30,65,110,150):
            detector=GrowingRings()
            for time in (10,10.067,10.133,10.2,10.4):
                self.assertFalse(self.observe(detector,time,radius).any())

    def test_moving_target_marker_short_arc_fits_cannot_invent_a_warning(self):
        # Held-out Vexis target-marker fits: the lower edge moves while several
        # larger fitted circles appear to expand about nearly the same centre.
        detector=GrowingRings()
        for at,radius,support in [(10,86,70),(10.067,91,71),(10.133,111,43)]:
            self.assertFalse(self.observe(detector,at,radius,support).any())
        detector=GrowingRings()
        for at,radius,support in [(10,63.5,75),(10.067,73.5,72),(10.133,88.5,54)]:
            self.assertFalse(self.observe(detector,at,radius,support).any())

    def test_quantized_radius_can_hold_one_frame_then_expand(self):
        detector=GrowingRings()
        self.assertFalse(self.observe(detector,10,60).any())
        self.assertFalse(self.observe(detector,10.067,60).any())
        self.assertTrue(self.observe(detector,10.133,75).any())

    def test_fading_rim_requires_three_expanding_observations_with_strong_history(self):
        for radii,supports,centres,expected in [
                ((68,74,84),(83,70,40),(200,200,200),True),
                ((68,74,84),(79,70,40),(200,200,200),False),
                ((68,74,84),(83,60,40),(200,200,200),False),
                ((84,84,84),(83,70,40),(200,200,200),False),
                ((68,74,84),(83,70,40),(200,200,210),False),
                ((54,60,70),(83,70,40),(200,200,200),False)]:
            detector=GrowingRings();hits=[]
            for i,(r,s,x) in enumerate(zip(radii,supports,centres)):
                hits.append(bool(self.observe(detector,10+i*.067,r,s,x).any()))
            self.assertFalse(hits[0]);self.assertFalse(hits[1])
            self.assertEqual(hits[-1],expected,(radii,supports,centres))

    def test_short_anchor_arc_needs_growth_strengthening_and_exact_centre(self):
        for x,radius,support,expected in [(200,110,75,True),(208,110,75,False),
                                         (200,95,75,False),(200,110,55,False)]:
            detector=GrowingRings()
            detector.observe([(x,150,95,45,40)],self.view,10,(400,300),self.allowed,(200,150))
            mask=detector.observe([(x,150,radius,support,40)],self.view,10.067,(400,300),self.allowed,(200,150))
            self.assertEqual(bool(mask.any()),expected,(x,radius,support))

    def test_expanding_gold_healing_dome_is_not_a_red_warning(self):
        background=np.full((1387,780,3),(190,196,201),np.uint8)
        view=MapView(self.view.screen_to_map,np.full((1387,780),255,np.uint8),30,0,background)
        reference=SimpleNamespace(align=lambda *args:view)
        for colour,expected in [((145,135,125),False),((185,110,115),True)]:
            detector=FlashEvidence(None)
            results=[]
            for t,radius in [(10,60),(10.067,75),(10.133,95)]:
                image=Image.fromarray(background.copy())
                ImageDraw.Draw(image).ellipse((390-radius,735-radius,390+radius,735+radius),outline=colour,width=8)
                results.append(detector.observe(image,t,reference) is not None)
            self.assertEqual(any(results),expected,colour)

    def test_cached_ray_geometry_still_rechecks_changed_terrain(self):
        ground=np.full((600,780),255,np.uint8);anchor=(390,300)
        points,_=prepare_escape_routes(ground,anchor,(780,600))
        self.assertGreater(len(points),0)
        ground[300,390]=0
        blocked,_=prepare_escape_routes(ground,anchor,(780,600))
        self.assertEqual(len(blocked),0)

    def test_colour_distance_cannot_wrap_unsigned_channel_errors(self):
        a=np.array([[[0,255,15],[201,20,120]]],np.uint8)
        b=np.array([[[255,0,50],[20,250,120]]],np.uint8)
        np.testing.assert_array_equal(colour_distance(a,b),np.abs(a.astype(int)-b.astype(int)).max(axis=2))

    def test_floor_result_reprojects_only_recent_registered_evidence(self):
        mask=np.zeros((300,400),np.uint8);mask[100:160,150:210]=255
        result=FloorResult(10,self.view,mask,mask,('floor',))
        shifted=SimpleNamespace(screen_to_map=np.float64([[1,0,20],[0,1,0]]))
        projected=result.project(shifted,10.2,(400,300))
        self.assertTrue(projected[1][120,135]);self.assertFalse(projected[1][120,200])
        self.assertIsNone(result.project(shifted,10.301,(400,300)))
        self.assertIsNone(result.project(shifted,9.9,(400,300)))
        self.assertIsNone(result.project(None,10.1,(400,300)))

    def test_empty_and_stationary_results_skip_resampling_but_still_expire(self):
        mask=np.zeros((300,400),np.uint8)
        shifted=SimpleNamespace(screen_to_map=np.float64([[1,0,20],[0,1,0]]))
        empty=FloorResult(10,self.view,mask,mask,())
        marked=mask.copy();marked[100:120,150:180]=255
        stationary=FloorResult(10,self.view,marked,marked,('ring',))
        with patch('legion.floor_scan.cv2.warpAffine',side_effect=AssertionError('unnecessary warp')):
            self.assertIs(empty.project(shifted,10.1,(400,300))[0],mask)
            self.assertIs(stationary.project(self.view,10.1,(400,300))[1],marked)
            self.assertIsNone(stationary.project(self.view,10.301,(400,300)))

    def test_detailed_circle_is_published_before_filled_floor_processing(self):
        from legion.floor_scan import FloorEvidence
        detector=FloorEvidence()
        image=Image.new('RGB',(390,693),(180,180,185))
        allowed=np.full((693,390),255,np.uint8)
        mask=np.zeros((1387,780),np.uint8);mask[600:720,300:450]=255
        early=FloorResult(10,self.view,mask,mask,('ring',))
        def floor(*args,**kwargs):
            self.assertIs(detector.latest_rings,early)
            self.assertEqual(detector.latest_rings.captured,10)
            return np.zeros_like(allowed)
        with patch.object(detector,'search_rings',return_value=early),patch('legion.floor_scan.warning_regions',side_effect=floor):
            result=detector.observe(image,allowed,np.asarray(image),allowed,self.view,10,(780,1387),(None,(195,367),[]))
        self.assertIs(detector.latest_rings,early)
        self.assertFalse(result.mask.any())

    def test_pending_floor_work_neither_blocks_rims_nor_builds_a_backlog(self):
        image=Image.new('RGB',(780,1387),(180,180,185))
        allowed=np.full((1387,780),255,np.uint8)
        view=MapView(self.view.screen_to_map,allowed,30,0,np.asarray(image))
        executor=SimpleNamespace(submit=lambda *args:pending)
        pending=Future()
        detector=FlashEvidence(None,executor=executor)
        reference=SimpleNamespace(align=lambda *args:view)
        with patch('legion.warning_scan.warning_regions',return_value=np.zeros((693,390),np.uint8)), \
             patch.object(detector.rings,'observe',side_effect=[np.zeros_like(allowed),allowed]), \
             patch.object(executor,'submit',wraps=executor.submit) as submit:
            self.assertIsNone(detector.observe(image,10,reference))
            self.assertIsNotNone(detector.observe(image,10.067,reference))
            self.assertEqual(submit.call_count,1)
            self.assertFalse(pending.done())

    def test_failed_floor_worker_is_not_silently_ignored(self):
        image=Image.new('RGB',(780,1387),(180,180,185))
        allowed=np.full((1387,780),255,np.uint8)
        view=MapView(self.view.screen_to_map,allowed,30,0,np.asarray(image))
        detector=FlashEvidence(None,executor=SimpleNamespace(submit=lambda *a:None))
        detector.floor_future=Future();detector.floor_future.set_exception(RuntimeError('floor failed'))
        with patch('legion.warning_scan.warning_regions',return_value=np.zeros((693,390),np.uint8)):
            with self.assertRaisesRegex(RuntimeError,'floor failed'):
                detector.observe(image,10,SimpleNamespace(align=lambda *args:view))

    def test_completed_detailed_warning_is_read_between_search_intervals(self):
        from unittest.mock import Mock
        image=Image.new('RGB',(780,1387),(180,180,185))
        allowed=np.full((1387,780),255,np.uint8)
        view=MapView(self.view.screen_to_map,allowed,30,0,np.asarray(image))
        executor=SimpleNamespace(submit=Mock())
        detector=FlashEvidence(None,executor=executor)
        detector.floor_future=Future()
        mask=np.zeros_like(allowed);mask[600:720,300:450]=255
        detector.floor_future.set_result(FloorResult(10,view,mask,mask,('ring',)))
        with patch('legion.warning_scan.warning_regions',return_value=np.zeros((693,390),np.uint8)) as detect:
            hit=detector.observe(image,10.067,SimpleNamespace(align=lambda *args:view),floor_scan=False)
        self.assertIsNotNone(hit)
        self.assertTrue(hit[650,350])
        self.assertFalse(detect.call_args.kwargs['ring_search'])
        executor.submit.assert_not_called()


class FreshControlTests(unittest.TestCase):
    def test_remembered_control_requires_fresh_visible_pixels_and_can_relocate(self):
        rng=np.random.default_rng(4)
        template=Image.fromarray(rng.integers(30,230,(20,24,3),dtype=np.uint8))
        locator=TemplateLocator(template,(0,0,1,1),.95,scales=(1,))
        image=Image.new('RGB',(200,160));image.paste(template,(20,30))
        self.assertIsNotNone(locator.locate(image))
        moved=Image.new('RGB',image.size);moved.paste(template,(140,100))
        self.assertGreater(locator.locate(moved).x,140)
        dimmed=Image.fromarray((np.asarray(moved)*.4).astype(np.uint8))
        self.assertIsNone(locator.locate(dimmed))
        self.assertIsNone(locator.locate(Image.new('RGB',image.size)))


if __name__=='__main__':unittest.main()
