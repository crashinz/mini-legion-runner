import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import cv2
from types import SimpleNamespace

from legion.warning_scan import FlashEvidence, FastWarningScanner, SceneryReference
from legion.avoidance import AvoidanceObserver
from test_avoidance import scene, PANEL


class FastScanTests(unittest.TestCase):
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
        self.assertIsNotNone(mapped.observe(warning,.16,reference))
        self.assertTrue(mapped.map_aligned)

    def test_map_reference_tracks_camera_and_rejects_stale_or_unmatched_scene(self):
        image,reference=self.reference_scene()
        moved=Image.fromarray(cv2.warpAffine(np.asarray(image),np.float32([[1,0,15],[0,1,8]]),image.size))
        self.assertIsNotNone(reference.align(moved,.2,PANEL))
        self.assertIsNone(reference.align(moved,1.26,PANEL))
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
            while scanner.stats()['frames']<4 and time.monotonic()<deadline:time.sleep(.02)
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
