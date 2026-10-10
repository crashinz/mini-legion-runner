import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import cv2
from types import SimpleNamespace

from legion.warning_scan import FlashEvidence, FastWarningScanner, SceneryReference, SceneryReferences, WarningMemory, ScanFrame, MapTracker, GrowingRings, valid_local_translation
from legion.avoidance import AvoidanceObserver
from legion.navigation import MapView
from test_avoidance import scene, PANEL


class FastScanTests(unittest.TestCase):
    def test_repeated_orange_spell_smoke_does_not_confirm_floor_warning(self):
        from legion.navigation import navigator_for_config
        from legion.warning_scan import warning_observation_mask
        from legion.floor_scan import FloorEvidence
        nav=navigator_for_config({'catalog_id':'f1002','avoidance_mode':'Dodge'})
        detector=FloorEvidence()
        for index in (1,2):
            image=Image.open(f'tests/fixtures/sareal-orange-smoke-{index}.png')
            view=nav.locate(image,None);self.assertIsNotNone(view)
            size=(image.width//2,image.height//2)
            small=lambda data:cv2.resize(data,size,interpolation=cv2.INTER_AREA)
            result=detector.observe(Image.fromarray(small(np.asarray(image))),
                cv2.resize(warning_observation_mask(image.size,None),size,interpolation=cv2.INTER_NEAREST),
                small(view.background),cv2.resize(view.walkable,size,interpolation=cv2.INTER_NEAREST),
                view,10+index/15,image.size)
            self.assertFalse(result.raw.any())
            self.assertFalse(result.mask.any())
            self.assertFalse(result.sources)

    def test_extra_warning_floor_does_not_authorize_clicks_or_include_left_hud(self):
        from legion.warning_scan import warning_observation_mask
        from legion.avoidance import world_mask
        observed=warning_observation_mask((780,1387),None)
        self.assertTrue(observed[540,80])
        self.assertFalse(world_mask((780,1387),None)[540,80])
        self.assertFalse(observed[670,70])  # reward chest
        self.assertFalse(observed[100,70])  # Leave
        self.assertFalse(observed[540,740])  # right-side controls
        self.assertFalse(warning_observation_mask((780,1387),(0,.38,.46,.72))[540,80])

    def test_warning_memory_unions_occluded_shapes_in_map_space_then_expires(self):
        memory=WarningMemory();view=self.ring_view()
        first=np.zeros((300,400),np.uint8);first[100:150,100:160]=255
        second=np.zeros_like(first);second[110:160,170:200]=255
        memory.observe(first,view,10)
        shifted=SimpleNamespace(screen_to_map=np.float64([[1,0,20],[0,1,0]]))
        memory.observe(second,shifted,10.2)
        combined=memory.project(shifted,10.3,(400,300))
        self.assertTrue(combined[120,90]);self.assertTrue(combined[120,190])
        self.assertFalse(combined[120,150]);self.assertEqual(memory.onset,10)
        memory.observe(second,shifted,12)
        self.assertFalse(memory.project(shifted,12,(400,300))[120,90])
        self.assertEqual(memory.onset,12)

    def test_idle_runner_wakes_immediately_for_confirmed_warning(self):
        from unittest.mock import Mock
        from legion.engine import Runner
        runner=object.__new__(Runner)
        runner.control=Mock();runner.last_warning_state='clear'
        ready=threading.Event();ready.set()
        runner.warning_scanner=SimpleNamespace(error=None,warning_ready=ready)
        with patch.object(ready,'wait',wraps=ready.wait) as wait:
            runner.wait_combat_frame()
        self.assertEqual(wait.call_count,1)
        self.assertFalse(ready.is_set())
        runner.control.wait.assert_not_called()

    def test_idle_runner_checks_stop_between_short_warning_waits(self):
        from unittest.mock import Mock
        from legion.engine import Runner,Stopped
        runner=object.__new__(Runner)
        runner.control=Mock();runner.control.check.side_effect=[None,None,Stopped()]
        runner.last_warning_state='clear';ready=threading.Event()
        runner.warning_scanner=SimpleNamespace(error=None,warning_ready=ready)
        with patch.object(ready,'wait',return_value=False) as wait:
            with self.assertRaises(Stopped):runner.wait_combat_frame()
        self.assertEqual(wait.call_count,1)
        self.assertLessEqual(wait.call_args.args[0],.025)

    def test_active_escape_has_no_idle_delay(self):
        from unittest.mock import Mock
        from legion.engine import Runner
        runner=object.__new__(Runner);runner.control=Mock()
        runner.last_warning_state='escape';ready=threading.Event()
        runner.warning_scanner=SimpleNamespace(error=None,warning_ready=ready)
        with patch.object(ready,'wait') as wait:runner.wait_combat_frame()
        wait.assert_not_called();runner.control.wait.assert_not_called()

    def test_skipped_telemetry_does_not_reset_health_confirmation(self):
        image=scene();start=time.monotonic()-1
        pending=[(image,start+i*.04) for i in range(12)]
        capture=SimpleNamespace(latest=lambda **kw:pending.pop(0) if pending else None)
        def detect(detector,*args,**kwargs):
            detector.view=None;detector.map_aligned=False
            detector.raw=np.zeros((1387,780),np.uint8);detector.sources=[]
            return None
        with patch.object(FlashEvidence,'observe',detect), \
                patch('legion.warning_scan.read_health',return_value=100) as health, \
                patch('legion.warning_scan.boss_bar',return_value=False):
            scanner=FastWarningScanner(capture,PANEL)
            try:
                deadline=time.monotonic()+2
                while scanner.frames<12 and time.monotonic()<deadline:time.sleep(.01)
            finally:scanner.close()
            self.assertIsNone(scanner.error)
            self.assertEqual(scanner.health.stable,100)
            self.assertGreater(health.call_count,1)
            self.assertLess(health.call_count,scanner.frames)

    def test_confirmed_warning_is_published_before_slow_health_telemetry(self):
        image=scene();captured=time.monotonic();release=threading.Event()
        mask=np.ones((1387,780),np.uint8)
        capture=SimpleNamespace(latest=lambda after=0,**kw:(image,captured) if after<captured else None)
        def detect(detector,*args,**kwargs):
            detector.view=None;detector.map_aligned=False;detector.raw=mask;detector.sources=['ring']
            return mask
        def health(*args):release.wait(1);return None
        with patch.object(FlashEvidence,'observe',detect),patch('legion.warning_scan.read_health',health):
            scanner=FastWarningScanner(capture,PANEL)
            try:
                self.assertTrue(scanner.published.wait(.5))
                sample=scanner.sample()
                self.assertIsNotNone(sample)
                self.assertIs(sample.mask,mask)
                self.assertFalse(release.is_set())
            finally:
                release.set();scanner.close()

    def test_fresh_unconsumed_flash_survives_a_later_clear_sample(self):
        scanner=object.__new__(FastWarningScanner);scanner.lock=threading.Lock()
        image=scene();view=object();mask=np.ones((1387,780),np.uint8)
        flash=ScanFrame(image,10,image,mask,view,10)
        clear=ScanFrame(image,10.1,image,None,view,None)
        scanner.latest_warning_sample=flash;scanner.latest_sample=clear
        with patch('legion.warning_scan.time.monotonic',return_value=10.2):
            self.assertIs(scanner.sample(after=9.9),flash)
            self.assertIs(scanner.sample(after=10),clear)
        with patch('legion.warning_scan.time.monotonic',return_value=10.46):
            self.assertIs(scanner.sample(after=9.9),clear)
        with patch('legion.warning_scan.time.monotonic',return_value=10.56):
            self.assertIsNone(scanner.sample(after=9.9))

    def test_occluded_local_track_requires_precise_distributed_translation(self):
        points=np.float64([(x,y) for y in (300,500,700) for x in (100,250,400,550)])
        matrix=np.float64([[1,0,20],[0,1,-10]])
        target=points+np.array([20,-10]);selected=np.ones((12,1),np.uint8)
        self.assertIsNotNone(valid_local_translation(points,target,matrix,selected))
        self.assertIsNone(valid_local_translation(points[:11],target[:11],matrix,selected[:11]))
        clustered=points*.1
        self.assertIsNone(valid_local_translation(clustered,clustered+[20,-10],matrix,selected))
        for altered in (np.float64([[1.02,0,20],[0,1.02,-10]]),
                        np.float64([[1,-.01,20],[.01,1,-10]]),
                        np.full((2,3),np.nan)):
            self.assertIsNone(valid_local_translation(points,target,altered,selected))
        noisy=target.copy();noisy[-1]+=[4,0]
        self.assertIsNone(valid_local_translation(points,noisy,matrix,selected))
        selected[-2:]=0
        self.assertIsNone(valid_local_translation(points,target,matrix,selected))

    def test_occlusion_recovery_uses_only_a_short_fresh_registered_reference(self):
        image,reference=self.reference_scene()
        moved_image=Image.fromarray(cv2.warpAffine(np.asarray(image),
            np.float32([[1,0,10],[0,1,6]]),image.size))
        points=np.float32([(x,y) for y in (150,225,275) for x in (75,130,190,245)])
        reference.points=np.concatenate((points,points+5,points+10)).reshape(-1,1,2)
        all_points=reference.points.reshape(-1,2)
        moved=all_points+[5,3]
        status=np.zeros((36,1),np.uint8);status[:12]=1
        flow=[(moved,status,np.zeros((36,1),np.float32)),(all_points,status,None)]
        with patch('legion.warning_scan.cv2.calcOpticalFlowPyrLK',side_effect=flow):
            view=reference.align(moved_image,.2,PANEL)
            self.assertIsNotNone(view)
            np.testing.assert_allclose(view.screen_to_map,[[1,0,-10],[0,1,-6]],atol=.05)
        with patch('legion.warning_scan.cv2.calcOpticalFlowPyrLK',side_effect=flow):
            self.assertIsNone(reference.align(moved_image,.36,PANEL))

    def test_stationary_patch_check_rejects_motion_and_never_extends_reference_lifetime(self):
        image,reference=self.reference_scene()
        with patch('legion.warning_scan.cv2.calcOpticalFlowPyrLK',side_effect=AssertionError('Unneeded flow')):
            view=reference.align(image,.1,PANEL)
            self.assertEqual(view.method,'scanner-stationary')
            np.testing.assert_array_equal(view.screen_to_map,reference.screen_to_map)
            self.assertIsNone(reference.align(image,2.01,PANEL))
        moved=Image.fromarray(cv2.warpAffine(np.asarray(image),
            np.float32([[1,0,1],[0,1,0]]),image.size))
        with patch('legion.warning_scan.cv2.calcOpticalFlowPyrLK',return_value=(None,None,None)) as flow:
            self.assertIsNone(reference.align(moved,.1,PANEL))
            flow.assert_called_once()

    def test_stationary_noise_allowance_does_not_accumulate_across_rebases(self):
        from legion.navigation import registration_mask
        image,reference=self.reference_scene();original=reference.gray.copy()
        pattern=np.indices(original.shape).sum(axis=0)%4
        with patch('legion.warning_scan.cv2.calcOpticalFlowPyrLK',return_value=(None,None,None)) as flow:
            for step in (1,2):
                noisy=np.clip(original.astype(np.int16)+(pattern<step),0,255).astype(np.uint8)
                view=reference.align(image,step*.1,PANEL,(noisy,registration_mask(image.size,PANEL)))
                self.assertIsNotNone(view)
                reference=reference.following(view,step*.1)
                np.testing.assert_array_equal(reference.gray,original)
            noisy=np.clip(original.astype(np.int16)+(pattern<3),0,255).astype(np.uint8)
            self.assertIsNone(reference.align(image,.3,PANEL,(noisy,registration_mask(image.size,PANEL))))
            flow.assert_called_once()

    def test_expired_seed_cannot_hide_a_fresh_tracking_failure_in_diagnostics(self):
        old=SimpleNamespace(captured=0,points=np.zeros((30,2)),failure='expired-reference',align=lambda *args:None)
        fresh=SimpleNamespace(captured=1,points=np.zeros((40,2)),failure='scenery-track-lost',align=lambda *args:None)
        references=SceneryReferences(fresh,old)
        self.assertIsNone(references.align(scene(),2.5,None))
        self.assertEqual(references.failure,'scenery-track-lost')

    def test_rolling_camera_tracks_motion_but_keeps_absolute_expiry(self):
        image,reference=self.reference_scene()
        references=SceneryReferences(reference)
        for t in (.1,.2,.4,.6,.8,1.,1.2,1.4,1.6,1.8,2.):
            moved=Image.fromarray(cv2.warpAffine(np.asarray(image),
                np.float32([[1,0,t*25],[0,1,t*12]]),image.size))
            view=references.align(moved,t,PANEL)
            self.assertIsNotNone(view)
            np.testing.assert_allclose(view.screen_to_map,
                [[1,0,-t*25],[0,1,-t*12]],atol=.8)
            self.assertGreaterEqual(len(view.scenery_points),12)
            self.assertEqual(references.rolling.origin_at,0)
        self.assertIsNone(references.align(moved,2.01,PANEL))
        self.assertIsNone(references.align(Image.new('RGB',image.size,'black'),1.9,PANEL))

    def test_rolling_track_rejects_accumulated_zoom_drift(self):
        image,reference=self.reference_scene();references=SceneryReferences(reference)
        self.assertIsNotNone(references.align(image,.1,PANEL))
        rolling=references.rolling
        drift=MapView(np.float64([[1.02,0,0],[0,1.02,0]]),
                      reference.walkable,30,0,reference.background)
        references.references=[]
        with patch.object(rolling,'align',return_value=drift):
            self.assertIsNone(references.align(image,.2,PANEL))
            self.assertEqual(references.failure,'rolling-camera-drift')

    def test_publishing_reference_preserves_the_workers_in_flight_bank(self):
        image,reference=self.reference_scene()
        scanner=object.__new__(FastWarningScanner)
        scanner.lock=threading.Lock();scanner.panel=PANEL
        scanner.reference=SceneryReferences(reference)
        worker_bank=scanner.reference
        view=MapView(reference.screen_to_map,reference.walkable,30,0,reference.background)
        scanner.set_reference(image,view,.2)
        self.assertIs(scanner.reference,worker_bank)
        # The worker may finish aligning after publication; its new rolling
        # reference must remain visible to the next scan.
        worker_bank.rolling=object()
        self.assertIs(scanner.reference.rolling,worker_bank.rolling)

    def test_repeated_subpixel_tracks_keep_original_reference_texture(self):
        image,reference=self.reference_scene();references=SceneryReferences(reference)
        original=reference.background.copy()
        for i in range(1,15):
            moved=Image.fromarray(cv2.warpAffine(np.asarray(image),
                np.float32([[1,0,i*.35],[0,1,i*.25]]),image.size))
            view=references.align(moved,i*.1,PANEL)
            self.assertIsNotNone(view)
            projected=cv2.warpAffine(original,view.screen_to_map,image.size,
                flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR)
            np.testing.assert_array_equal(view.background,projected)
            self.assertIs(references.rolling.base_background,reference.background)

    def test_odd_height_resizing_does_not_invent_camera_motion(self):
        image,reference=self.reference_scene()
        view=reference.align(image,.1,PANEL)
        np.testing.assert_allclose(view.screen_to_map,[[1,0,0],[0,1,0]],atol=.05)

    def test_thin_dark_ship_rim_needs_expansion_and_rejects_gold(self):
        from legion.avoidance import warning_rings
        background=np.full((694,390,3),(233,161,31),np.uint8)
        allowed=np.full((694,390),255,np.uint8);glow=np.zeros_like(allowed,dtype=bool)
        full=np.full((1388,780),255,np.uint8)
        cases=[((165,69,8),(80,98,116),True),
               ((165,69,8),(116,116,116),False),
               ((178,142,33),(80,98,116),False),
               ((220,194,70),(80,98,116),False)]
        for colour,radii,expected in cases:
            tracker=GrowingRings();hits=[]
            for i,radius in enumerate(radii):
                image=Image.fromarray(background.copy());r=radius/2
                ImageDraw.Draw(image).arc((195-r,350-r,195+r,350+r),0,270,fill=colour,width=2)
                rings=warning_rings(np.asarray(image),background,allowed,allowed,glow,.5)
                rings=[(x*2,y*2,r*2,support,run) for x,y,r,support,run in rings]
                hits.append(bool(tracker.observe(rings,self.ring_view(),i*.1,(780,1388),full).any()))
            self.assertFalse(hits[0])
            self.assertEqual(any(hits),expected,(colour,radii))

    def test_panel_change_preserves_registered_evidence_but_discards_published_pixels(self):
        scanner=object.__new__(FastWarningScanner)
        scanner.lock=threading.Lock();scanner.panel=None;scanner.panel_generation=0
        scanner.detector=FlashEvidence(None);scanner.reference=object()
        scanner.memory=WarningMemory();memory=scanner.memory
        mask=np.zeros((300,400),np.uint8);mask[100:130,100:130]=255
        scanner.memory.observe(mask,self.ring_view(),10)
        rings=scanner.detector.rings;reference=scanner.reference
        scanner.latest_sample=object();scanner.signal=object()
        scanner.set_panel(PANEL)
        self.assertIs(scanner.memory,memory);self.assertIs(scanner.reference,reference)
        self.assertIs(scanner.detector.rings,rings)
        self.assertIsNone(scanner.latest_sample);self.assertIsNone(scanner.signal)
        self.assertEqual(scanner.panel_generation,1)
        self.assertTrue(scanner.memory.project(self.ring_view(),10.2,(400,300)).any())
        self.assertIsNone(scanner.memory.project(self.ring_view(),11.3,(400,300)))

    def test_panel_change_during_processing_cannot_publish_old_layout_sample(self):
        entered=threading.Event();release=threading.Event()
        image=scene()
        class Capture:
            delivered=False
            def latest(self,after=0):
                if self.delivered:return None
                self.delivered=True;return image,time.monotonic()
        def process(detector,*args,**kwargs):
            entered.set();release.wait(2)
            detector.view=None;detector.map_aligned=False;detector.raw=np.zeros((1387,780),np.uint8)
            return None
        with patch.object(FlashEvidence,'observe',process):
            scanner=FastWarningScanner(Capture(),None)
            try:
                self.assertTrue(entered.wait(2));scanner.set_panel(PANEL);release.set()
                scanner.close()
                self.assertEqual(scanner.frames,0)
                self.assertIsNone(scanner.latest_sample)
                self.assertIsNone(scanner.error)
            finally:release.set();scanner.close()

    def ring_view(self,shift=0):
        return SimpleNamespace(screen_to_map=np.float64([[1,0,shift],[0,1,0]]))

    def test_growing_arc_confirms_across_flash_gap_and_camera_motion(self):
        rings=GrowingRings();allowed=np.full((300,400),255,np.uint8)
        self.assertFalse(rings.observe([(200,150,65,80,50)],self.ring_view(),10,(400,300),allowed).any())
        rings.observe([],self.ring_view(10),10.1,(400,300),allowed)
        mask=rings.observe([(180,150,85,85,50)],self.ring_view(20),10.2,(400,300),allowed)
        self.assertTrue(mask[150,180]);self.assertFalse(mask[150,290])

    def test_ring_cannot_confirm_stale_same_frame_unmapped_or_unrelated_centre(self):
        allowed=np.full((300,400),255,np.uint8)
        for t,view,x in [(10,self.ring_view(),200),(10.41,self.ring_view(),200),(10.1,None,200),(10.1,self.ring_view(),270)]:
            rings=GrowingRings()
            rings.observe([(200,150,65,80,50)],self.ring_view(),10,(400,300),allowed)
            self.assertFalse(rings.observe([(x,150,80,80,50)],view,t,(400,300),allowed).any())

    def test_repeated_arcs_need_expansion_even_when_large_or_strong(self):
        allowed=np.full((300,400),255,np.uint8)
        for radius,support,expected in [(65,80,False),(110,50,False),(110,80,False)]:
            rings=GrowingRings();candidate=[(200,150,radius,support,40)]
            rings.observe(candidate,self.ring_view(),10,(400,300),allowed)
            self.assertEqual(bool(rings.observe(candidate,self.ring_view(),10.1,(400,300),allowed).any()),expected)

    def test_expanding_small_spell_burst_is_not_a_warning_sized_arc(self):
        rings=GrowingRings();allowed=np.full((300,400),255,np.uint8)
        rings.observe([(200,150,55,100,70)],self.ring_view(),10,(400,300),allowed)
        self.assertFalse(rings.observe([(200,150,70,100,70)],self.ring_view(),10.1,(400,300),allowed).any())

    def test_ring_mask_respects_excluded_controls_and_seeds_expire(self):
        allowed=np.full((300,400),255,np.uint8);allowed[:,200:]=0;rings=GrowingRings()
        rings.observe([(180,150,80,80,50)],self.ring_view(),10,(400,300),allowed)
        self.assertAlmostEqual(rings.seeds(self.ring_view(20),10.1)[0][0],160)
        self.assertTrue(rings.seeds(self.ring_view(),10.21))
        self.assertFalse(rings.seeds(self.ring_view(),10.31))
        mask=rings.observe([(180,150,95,90,50)],self.ring_view(),10.1,(400,300),allowed)
        self.assertTrue(mask[150,180]);self.assertFalse(mask[:,200:].any())

    def test_half_resolution_scanner_recognizes_map_red_arc_but_rejects_gold_and_small_target(self):
        background=np.full((1387,780,3),(170,160,140),np.uint8)
        view=MapView(np.float64([[1,0,0],[0,1,0]]),np.full((1387,780),255,np.uint8),30,0,background)
        reference=SimpleNamespace(align=lambda *args:view)
        for colour,radius,expected in [((185,110,98),120,True),((185,170,65),120,False),
                                       ((185,110,98),30,False),((255,230,230),120,False)]:
            detector=FlashEvidence(None);image=Image.fromarray(background.copy())
            ImageDraw.Draw(image).ellipse((390-radius,700-radius,390+radius,700+radius),outline=colour,width=3 if radius==30 else 10)
            detector.observe(image,10,reference)
            result=detector.observe(image,10.1,reference)
            self.assertEqual(result is not None,expected,(colour,radius))

    def test_processed_frame_survives_normal_analysis_delay_but_expires(self):
        scanner=object.__new__(FastWarningScanner);scanner.lock=threading.Lock()
        frame=scene();scanner.latest_sample=ScanFrame(frame,10,frame,None,None,None)
        with patch('legion.warning_scan.time.monotonic',return_value=10.3):
            self.assertIs(scanner.sample(),scanner.latest_sample)
            self.assertIsNone(scanner.sample(after=10))
        with patch('legion.warning_scan.time.monotonic',return_value=10.46):
            self.assertIsNone(scanner.sample())

    def test_new_registered_flash_memory_wins_over_older_flash_image(self):
        scanner=object.__new__(FastWarningScanner);scanner.lock=threading.Lock()
        frame=scene();mask=np.ones((1387,780),np.uint8)
        old=ScanFrame(frame,10,frame,mask,object(),10)
        current=ScanFrame(frame,10.2,frame,mask,object(),10,True)
        scanner.latest_warning_sample=old;scanner.latest_sample=current
        with patch('legion.warning_scan.time.monotonic',return_value=10.35):
            self.assertIs(scanner.sample(),current)
            self.assertIsNone(scanner.sample(after=10.2))
        with patch('legion.warning_scan.time.monotonic',return_value=10.7):
            self.assertIsNone(scanner.sample())

    def test_clear_or_unregistered_new_frame_does_not_erase_a_flash(self):
        scanner=object.__new__(FastWarningScanner);scanner.lock=threading.Lock()
        frame=scene();mask=np.ones((1387,780),np.uint8)
        old=ScanFrame(frame,10,frame,mask,object(),10)
        scanner.latest_warning_sample=old
        for current in (ScanFrame(frame,10.2,frame,None,object(),None),
                        ScanFrame(frame,10.2,frame,mask,None,10,True)):
            scanner.latest_sample=current
            with patch('legion.warning_scan.time.monotonic',return_value=10.35):
                self.assertIs(scanner.sample(),old)

    def test_runner_waits_for_pending_registered_analysis(self):
        from unittest.mock import Mock
        from legion.engine import Runner
        from test_runner import config,Device,FastControl
        cfg=config();cfg['avoidance_mode']='Dodge';frame=scene()
        runner=Runner(Device([frame]),cfg,FastControl());runner.in_combat=True
        runner.warning_scanner=Mock();runner.warning_scanner.error=None
        sample=ScanFrame(frame,10,frame,None,object(),None)
        runner.warning_scanner.sample.side_effect=[None,sample]
        runner.map_tracker=Mock()
        self.assertIs(runner.screen(),frame)
        self.assertIs(runner.fast_map_view,sample.view)
        self.assertEqual(runner.last_scan_frame,10)

    def test_delayed_confirmed_scan_reaches_runner_without_ret_timestamp(self):
        from unittest.mock import Mock
        from legion.engine import Runner
        from test_runner import config,Device,FastControl
        cfg=config();cfg['avoidance_mode']='Dodge';frame=scene('circle')
        mask=np.ones((1387,780),np.uint8)
        scanner=object.__new__(FastWarningScanner);scanner.lock=threading.Lock();scanner.signal=None
        sample=ScanFrame(frame,10,frame,mask,object(),9.9)
        scanner.latest_warning_sample=scanner.latest_sample=sample
        runner=Runner(Device([frame]),cfg,FastControl());runner.in_combat=True
        runner.warning_scanner=scanner
        runner.live_capture=Mock();runner.live_capture.latest.return_value=(scene(),10.4)
        with patch('legion.warning_scan.time.monotonic',return_value=10.55):
            self.assertIsNone(scanner.sample())  # Ordinary consumer's deadline stays strict.
            self.assertIs(runner.screen(),frame)
        self.assertIs(runner.fast_map_view,sample.view)
        self.assertIs(runner.fast_warning_mask,mask)
        self.assertEqual(runner.capture_started,10)  # Still too old for joystick input.
        self.assertEqual(runner.warning_observed_at,9.9)

    def test_flash_survives_busy_planner_and_is_reprojected_to_current_camera(self):
        image=scene();mask=np.zeros((1387,780),np.uint8);mask[600:700,300:400]=255
        view=MapView(np.float64([[1,0,0],[0,1,0]]),np.ones_like(mask),30,0,np.asarray(image))
        memory=WarningMemory();memory.observe(mask,view,10)
        shifted=MapView(np.float64([[1,0,20],[0,1,0]]),view.walkable,30,0,view.background)
        result=memory.project(shifted,10.8,image.size)
        self.assertTrue(result[650,285]);self.assertFalse(result[650,395])
        self.assertEqual(memory.onset,10)
        self.assertIsNone(memory.project(None,10.8,image.size))
        self.assertIsNone(memory.project(shifted,9.9,image.size))
        self.assertIsNone(memory.project(shifted,11.21,image.size))

    def test_raw_capture_does_not_discard_pending_analysis_for_that_frame(self):
        from unittest.mock import Mock
        from legion.engine import Runner
        from test_runner import config,Device,FastControl
        cfg=config();cfg['avoidance_mode']='Dodge'
        frame=scene('circle');mask=np.ones((1387,780),np.uint8)
        runner=Runner(Device([frame]),cfg,FastControl());runner.in_combat=True
        runner.last_video_frame=10.2;runner.last_scan_frame=10
        runner.warning_scanner=Mock();runner.warning_scanner.warning.return_value=None
        runner.warning_scanner.sample.return_value=ScanFrame(frame,10.1,frame,mask,None,10.1)
        runner.live_capture=Mock();runner.live_capture.latest.return_value=(scene(),10.3)
        self.assertIs(runner.screen(),frame)
        self.assertIs(runner.fast_warning_mask,mask)
        self.assertEqual(runner.last_video_frame,10.2)
        self.assertEqual(runner.last_scan_frame,10.1)

    def test_external_map_mode_never_blocks_for_absolute_map_matching(self):
        from unittest.mock import Mock
        navigator=Mock();observer=AvoidanceObserver(PANEL,navigator=navigator)
        observer.update(scene(),0,map_managed=True)
        plan=observer.update(scene('circle'),.1,map_managed=True)
        self.assertEqual(plan.state,'checking');navigator.locate.assert_not_called()
        image=scene('circle');mask=np.ones((1387,780),np.uint8)*255
        view=MapView(np.float64([[1,0,0],[0,1,0]]),mask,30,0,np.asarray(scene()))
        plan=observer.update(image,.15,fast_warning=np.zeros_like(mask),map_view=view,map_managed=True)
        self.assertEqual(plan.state,'checking')
        observer.update(image,.2,fast_warning=mask,map_view=view,map_managed=True)
        self.assertIs(observer.current_view,view);navigator.locate.assert_not_called()
        plan=observer.update(image,.3,fast_warning=mask,map_managed=True)
        self.assertEqual(plan.state,'blocked')

    def test_warning_clock_measures_both_origins_but_never_triggers_on_time(self):
        scanner=object.__new__(FastWarningScanner)
        scanner.go_at=10;scanner.combat_at=None;scanner.combat_frames=0
        scanner.last_warning_at=None;scanner.timing_events=[]
        scanner.timing(True,False,20);scanner.timing(True,False,20.1)
        scanner.timing(True,False,35)
        self.assertEqual(len(scanner.timing_events),1)
        scanner.timing(True,True,45.1)
        self.assertIn('35.10s after Go',scanner.timing_events[-1])
        self.assertIn('25.00s after first boss health display',scanner.timing_events[-1])
        scanner.timing(True,True,45.2)
        self.assertEqual(len(scanner.timing_events),2)

    def test_map_worker_refreshes_references_and_closes_without_input(self):
        from unittest.mock import Mock
        image=scene()
        class Capture:
            def latest(self,after=0):return image,time.monotonic()
        scanner=Mock();navigator=Mock()
        navigator.locate.return_value=MapView(np.float64([[1,0,0],[0,1,0]]),np.ones((1387,780),np.uint8),30,0,np.asarray(image))
        tracker=MapTracker(Capture(),navigator,scanner,PANEL)
        deadline=time.monotonic()+2
        while not scanner.set_reference.called and time.monotonic()<deadline:time.sleep(.01)
        tracker.set_panel(None)
        calls=scanner.set_reference.call_count
        deadline=time.monotonic()+2
        while scanner.set_reference.call_count==calls and time.monotonic()<deadline:time.sleep(.01)
        self.assertGreater(scanner.set_reference.call_count,calls)
        self.assertIsNone(navigator.locate.call_args.args[1])
        tracker.close()
        self.assertFalse(tracker.thread.is_alive());self.assertIsNone(tracker.error)
        self.assertGreater(tracker.matches,0)
        scanner.set_reference.assert_called()
        navigator.reset.assert_not_called()  # Preserve the caller's verified approach hint.

    def reference_scene(self):
        noise=np.random.default_rng(12).integers(-25,26,(1387,780,1))
        rgb=np.clip(np.array([220,180,100])+noise,0,255).astype(np.uint8)
        image=Image.fromarray(rgb)
        view=SimpleNamespace(background=rgb,walkable=np.full((1387,780),255,np.uint8))
        return image,SceneryReference(image,view,0,PANEL)

    def test_map_comparison_finds_small_early_red_fill_on_yellow_ground(self):
        image,reference=self.reference_scene()
        warning=image.copy();ImageDraw.Draw(warning).ellipse((420,610,480,675),fill=(220,105,70))
        plain=FlashEvidence(PANEL)
        plain.observe(warning,.08)
        self.assertIsNone(plain.observe(warning,.16))
        mapped=FlashEvidence(PANEL)
        mapped.observe(warning,.08,reference)
        # Small fragments also occur in red attack effects. Map colour alone is
        # insufficient: require three distinct frames across the consistency span.
        self.assertIsNone(mapped.observe(warning,.16,reference))
        self.assertIsNotNone(mapped.observe(warning,.28,reference))
        self.assertTrue(mapped.map_aligned)

    def test_map_reference_tracks_camera_and_rejects_stale_or_unmatched_scene(self):
        image,reference=self.reference_scene()
        moved=Image.fromarray(cv2.warpAffine(np.asarray(image),np.float32([[1,0,15],[0,1,8]]),image.size))
        self.assertIsNotNone(reference.align(moved,.2,PANEL))
        self.assertIsNone(reference.align(moved,2.01,PANEL))
        self.assertIsNone(reference.align(Image.new('RGB',image.size,'black'),.2,PANEL))
        detector=FlashEvidence(PANEL);detector.observe(moved,.1,reference)
        self.assertIsNone(detector.observe(moved,.2,reference))

    def test_small_orange_actor_and_fire_patches_are_not_early_ground_tint(self):
        from legion.avoidance import warning_regions,world_mask
        for colour in ((225,110,70),(230,100,25)):
            image=scene();background=np.asarray(image).copy()
            ImageDraw.Draw(image).ellipse((420,610,480,675),fill=colour)
            mask=warning_regions(image,world_mask(image.size,PANEL),background,np.full((1387,780),255,np.uint8),early=True)
            self.assertFalse(mask.any())

    def test_brief_flash_between_slow_checks_is_confirmed(self):
        detector=FlashEvidence(PANEL)
        self.assertIsNone(detector.observe(scene(),0))
        self.assertIsNone(detector.observe(scene('circle'),.08))
        evidence=detector.observe(scene('circle'),.16)
        self.assertIsNotNone(evidence)
        self.assertIsNone(detector.observe(scene(),.24))
        # The slow planner's first warning frame can use independently confirmed evidence.
        observer=AvoidanceObserver(PANEL)
        plan=observer.update(scene('circle'),.2,evidence)
        self.assertIn(plan.state,('candidate','blocked'))
        self.assertTrue(observer.diagnostic['fast_scan_confirmed'])

    def test_one_frame_noise_large_gaps_ui_and_target_rings_do_not_confirm(self):
        detector=FlashEvidence(PANEL)
        for t,kind in [(0,None),(.08,'circle'),(.16,None),(.24,'small-ring'),(.32,'small-ring'),(.4,'ui'),(.48,'ui'),(.56,'circle'),(1,'circle')]:
            self.assertIsNone(detector.observe(scene(kind),t))

    def test_retained_evidence_expires_and_does_not_replay_consumed_frame(self):
        scanner=object.__new__(FastWarningScanner)
        scanner.lock=threading.Lock()
        scanner.signal=(scene('circle'),10,scene('circle'),np.ones((1387,780),np.uint8))
        with patch('legion.warning_scan.time.monotonic',return_value=10.2):
            self.assertIsNotNone(scanner.warning(after=9))
            self.assertIsNone(scanner.warning(after=10))
        with patch('legion.warning_scan.time.monotonic',return_value=10.36):
            self.assertIsNone(scanner.warning())

    def test_scanner_keeps_working_while_planner_is_busy_and_closes(self):
        image=scene('circle')
        class Capture:
            def latest(self,after=0):return image,time.monotonic()
        scanner=FastWarningScanner(Capture(),PANEL)
        try:
            deadline=time.monotonic()+3
            while (scanner.stats()['frames']<4 or scanner.warning() is None) and time.monotonic()<deadline:time.sleep(.02)
            self.assertGreaterEqual(scanner.stats()['frames'],4)
            signal=scanner.warning()
            self.assertIsNotNone(signal)
            self.assertIs(signal[0],image)
        finally:scanner.close()
        self.assertFalse(scanner.thread.is_alive())
        self.assertIsNone(scanner.warning())

    def test_scan_failure_is_reported_without_stopping_main_capture(self):
        class Capture:
            def latest(self,after=0):raise RuntimeError('capture failed')
        scanner=FastWarningScanner(Capture(),PANEL)
        scanner.thread.join(timeout=2)
        self.assertEqual(scanner.stats()['error'],'capture failed')
        scanner.close()

    def test_runner_uses_exact_flash_frame_and_clears_mask_on_next_capture(self):
        from unittest.mock import Mock
        from legion.engine import Runner
        from test_runner import config, Device, FastControl
        cfg=config();cfg['avoidance_mode']='Dodge'
        warning=scene('circle');clear=scene()
        mask=np.ones((1387,780),np.uint8)
        runner=Runner(Device([clear]),cfg,FastControl());runner.in_combat=True
        runner.warning_scanner=Mock()
        runner.warning_scanner.warning.side_effect=[(warning,10,warning,mask),None]
        runner.live_capture=Mock();runner.live_capture.latest.return_value=(clear,10.1)
        self.assertIs(runner.screen(),warning)
        self.assertEqual(runner.capture_started,10)
        self.assertIs(runner.fast_warning_mask,mask)
        runner.screen()
        self.assertEqual(runner.capture_started,10.1)
        self.assertIsNone(runner.fast_warning_mask)
