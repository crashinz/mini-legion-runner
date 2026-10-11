"""An accepted pose is reusable only on its own immutable captured pixels."""
import queue
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from legion.navigation import MapView, navigator_for_config
from legion.warning_scan import FastWarningScanner, FlashEvidence


def scene(size=(780,1387)):
    image=Image.new('RGB',size,(100,110,120))
    return image,MapView(np.float64([[1,0,0],[0,1,0]]),
        np.full((size[1],size[0]),255,np.uint8),24,.4,
        np.array(image),scenery_points=np.float32([[50,300],[500,700]]))


class ExactMapHandoffTests(unittest.TestCase):
    def scanner(self):
        with patch('legion.warning_scan.threading.Thread.start'):
            scanner=FastWarningScanner(SimpleNamespace(latest=lambda **kwargs:None),None)
        scanner.thread=Mock()
        self.addCleanup(scanner.close)
        return scanner

    def publish(self,scanner,image,view,captured=10):
        # Accepted registration and the ability to seed future flow are separate.
        with patch('legion.warning_scan.SceneryReference') as seed:
            seed.return_value.usable.return_value=False
            scanner.set_reference(image,view,captured)

    def test_exact_identity_time_and_panel_generation_are_required(self):
        scanner=self.scanner();image,view=scene()
        self.publish(scanner,image,view)
        self.assertIsNotNone(scanner.exact_view(image,10,None,0))
        for other,at,panel,generation in ((image.copy(),10,None,0),
                (image,10.000001,None,0),(image,9.999999,None,0),
                (image,10,(.1,.2,.3,.4),0),(image,10,None,1)):
            self.assertIsNone(scanner.exact_view(other,at,panel,generation))
        scanner.set_panel((.1,.2,.3,.4));scanner.set_panel(None)
        self.assertIsNone(scanner.exact_view(image,10,None,2))

    def test_snapshot_isolated_from_publisher_and_getter_wrappers(self):
        scanner=self.scanner();image,view=scene()
        originals=[a.copy() for a in (view.screen_to_map,view.walkable,view.background,view.scenery_points)]
        self.publish(scanner,image,view)
        first=scanner.exact_view(image,10,None,0)
        for array in (view.screen_to_map,view.walkable,view.background,view.scenery_points):array[:]=0
        for name,expected in zip(('screen_to_map','walkable','background','scenery_points'),originals):
            actual=getattr(first,name)
            np.testing.assert_array_equal(actual,expected)
            with self.assertRaises(ValueError):actual.flat[0]=0
            with self.assertRaises(ValueError):actual.setflags(write=True)
        first.screen_to_map=np.zeros((2,3));first.inliers=0;first.background=None
        second=scanner.exact_view(image,10,None,0)
        self.assertIsNot(first,second)
        np.testing.assert_array_equal(second.screen_to_map,originals[0])
        self.assertEqual(second.inliers,24);self.assertIsNotNone(second.background)

    def test_mutating_original_panel_cannot_rebind_snapshot_to_new_layout(self):
        scanner=self.scanner();image,view=scene();panel=[.1,.2,.3,.4]
        scanner.set_panel(panel);self.publish(scanner,image,view)
        self.assertIsNotNone(scanner.exact_view(image,10,panel,1))
        self.assertEqual(scanner.accepted_map_frame.panel,tuple(panel))
        panel[1]=.25
        self.assertIsNone(scanner.exact_view(image,10,panel,1))
        self.assertEqual(scanner.accepted_map_frame.panel,(.1,.2,.3,.4))

    def test_failed_locate_and_older_publication_do_not_replace_newest(self):
        scanner=self.scanner();image,view=scene();old=image.copy()
        self.publish(scanner,image,view,10)
        scanner.set_reference(old,None,11)
        self.publish(scanner,old,view,9.9)
        self.assertIsNotNone(scanner.exact_view(image,10,None,0))
        self.assertIsNone(scanner.exact_view(old,9.9,None,0))
        self.assertIsNone(scanner.exact_view(old,11,None,0))

    def test_panel_change_during_copy_discards_snapshot_and_future_seed(self):
        scanner=self.scanner();image,view=scene()
        from legion.warning_scan import AcceptedMapFrame
        original=AcceptedMapFrame.from_view
        def raced(*args,**kwargs):
            result=original(*args,**kwargs)
            scanner.set_panel((.1,.2,.3,.4));scanner.set_panel(None)
            return result
        with patch.object(AcceptedMapFrame,'from_view',side_effect=raced), \
                patch('legion.warning_scan.SceneryReference') as seed:
            scanner.set_reference(image,view,10)
        seed.assert_not_called()
        self.assertIsNone(scanner.exact_view(image,10,None,2))
        self.assertIsNone(scanner.reference)

    def test_accepted_view_available_before_future_seed_is_built(self):
        scanner=self.scanner();image,view=scene();observed=[]
        def seed(*args,**kwargs):
            observed.append(scanner.exact_view(image,10,None,0))
            return SimpleNamespace(usable=lambda minimum:False)
        with patch('legion.warning_scan.SceneryReference',side_effect=seed):
            scanner.set_reference(image,view,10)
        self.assertIsNotNone(observed[0]);self.assertIsNone(scanner.reference)

    def test_stopped_or_failed_scanner_does_not_offer_pose(self):
        scanner=self.scanner();image,view=scene();self.publish(scanner,image,view)
        scanner.error='failed'
        self.assertIsNone(scanner.exact_view(image,10,None,0))
        scanner.error=None;scanner.stopped.set()
        self.assertIsNone(scanner.exact_view(image,10,None,0))

    def observe(self,detector,image,at,reference,provider):
        with patch('legion.warning_scan.warning_regions'), \
                patch('legion.avoidance.sector_rim_arcs',return_value=[]):
            return detector.observe(image,at,reference,floor_scan=False,validated_view=provider)

    def test_pre_alignment_hit_skips_flow_without_changing_capture_clock(self):
        scanner=self.scanner();image,view=scene();self.publish(scanner,image,view)
        detector=FlashEvidence(None);reference=Mock()
        provider=lambda img,at,panel:scanner.exact_view(img,at,panel,0)
        self.assertIsNone(self.observe(detector,image,10,reference,provider))
        reference.align.assert_not_called()
        self.assertEqual(detector.map_handoff,'before')
        self.assertEqual(detector.rim_floor[-1][0],10)
        self.assertEqual(detector.source_observations,())

    def test_handoff_arriving_during_failed_alignment_is_used_once(self):
        scanner=self.scanner();image,view=scene();detector=FlashEvidence(None)
        def alignment(*args):self.publish(scanner,image,view);return None
        reference=SimpleNamespace(align=Mock(side_effect=alignment))
        provider=Mock(side_effect=lambda img,at,panel:scanner.exact_view(img,at,panel,0))
        self.assertIsNone(self.observe(detector,image,10,reference,provider))
        self.assertTrue(detector.map_aligned)
        self.assertEqual(detector.map_handoff,'after_failure')
        self.assertEqual(provider.call_count,2);reference.align.assert_called_once()
        self.assertEqual(len(detector.rim_floor),1)

    def test_miss_keeps_successful_flow_and_unmapped_fallback(self):
        image,view=scene();detector=FlashEvidence(None);provider=Mock(return_value=None)
        reference=SimpleNamespace(align=Mock(return_value=view))
        self.observe(detector,image,10,reference,provider)
        self.assertIs(detector.view,view);self.assertIsNone(detector.map_handoff)
        provider.assert_called_once_with(image,10,None)
        reference.align.return_value=None;provider.reset_mock()
        self.assertIsNone(self.observe(detector,image,10.1,reference,provider))
        self.assertFalse(detector.map_aligned);self.assertEqual(provider.call_count,2)
        self.assertEqual([row[0] for row in detector.rim_floor],[10])

    def test_real_worker_does_not_reobserve_handoff_or_renew_confirmation(self):
        image,view=scene();frames=queue.Queue()
        class Capture:
            def latest(self,after=0):
                try:return frames.get_nowait()
                except queue.Empty:return None
        scanner=FastWarningScanner(Capture(),None)
        mask=np.zeros_like(view.walkable);mask[650:720,350:430]=255
        try:
            self.publish(scanner,image,view)
            scanner.detector.executor=None
            # Execute the real detector/worker path; only the image classifiers
            # are controlled so this tests delivery, not another detector policy.
            original=scanner.detector.observe
            def without_floor(*args,**kwargs):kwargs['floor_scan']=False;return original(*args,**kwargs)
            with patch.object(scanner.detector,'observe',side_effect=without_floor), \
                    patch('legion.warning_scan.warning_regions'), \
                    patch('legion.avoidance.sector_rim_arcs',return_value=[]), \
                    patch.object(scanner.detector.rings,'observe',return_value=mask), \
                    patch('legion.warning_scan.read_health',return_value=None), \
                    patch('legion.warning_scan.boss_bar',return_value=None):
                frames.put((image,10))
                self.assertTrue(scanner.published.wait(2),scanner.error)
                self.assertEqual(scanner.stats()['confirmed_frames'],1)
                self.assertEqual(scanner.stats()['exact_map_hits'],{'before':1,'after_failure':0})
                self.assertEqual(scanner.last_confirmation(),10)
                self.assertEqual(scanner.latest_sample.source_observations,(('ring',10),))
                scanner.published.clear();self.publish(scanner,image,view)
                self.assertFalse(scanner.published.wait(.06),'A pose publication is not a new video observation')
                self.assertEqual(scanner.stats()['confirmed_frames'],1)
                self.assertEqual(len(scanner.detector.rim_floor),1)
        finally:scanner.close()
        self.assertIsNone(scanner.error)

    def test_recorded_accepted_edvan_pose_survives_unusable_future_seed(self):
        fixture=Path(__file__).parent/'fixtures/ed-van-first-cast-camera-step.npz'
        with np.load(fixture,allow_pickle=False) as saved:
            image=Image.fromarray(saved['rgb'][2]);captured=float(saved['times'][2])
        navigator=navigator_for_config(dict(avoidance_mode='Dodge',catalog_id='S_f1003'))
        with patch('legion.navigation.time.monotonic',return_value=100+captured):
            view=navigator.locate(image,None,prefer_recent=True,prefer_features=True)
        self.assertIsNotNone(view);self.assertGreaterEqual(view.inliers,18);self.assertLess(view.error,1)
        anchor_at=navigator.tracking_at;scanner=self.scanner()
        self.publish(scanner,image,view,captured)
        detector=FlashEvidence(None)
        self.observe(detector,image,captured,SimpleNamespace(align=Mock(return_value=None)),
            lambda img,at,panel:scanner.exact_view(img,at,panel,0))
        self.assertTrue(detector.map_aligned);self.assertEqual(detector.map_handoff,'before')
        self.assertEqual(navigator.tracking_at,anchor_at)
        np.testing.assert_array_equal(detector.view.screen_to_map,view.screen_to_map)


if __name__=='__main__':unittest.main()
