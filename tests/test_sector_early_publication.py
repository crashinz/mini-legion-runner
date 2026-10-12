"""Confirmed current sectors reach the runner before slower circle detection."""
from pathlib import Path
import queue
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np
from PIL import Image

from legion import avoidance
from legion.navigation import MapView
from legion.warning_scan import (FastWarningScanner,FlashEvidence,WarningEvidence,
                                 recovery_capture_context)
from tests.test_moonclaw_cone_onsets import decode


class EarlySectorPublicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=Path(__file__).parent/'fixtures/moonclaw-133103/grom-sparse-first-sweep.npz'
        with np.load(path,allow_pickle=False) as saved:
            cls.images=[Image.fromarray(rgb) for rgb in decode(saved['images'])]
            backgrounds=decode(saved['backgrounds'])
            shape=tuple(saved['walkable_shape'])
            walkable=np.unpackbits(saved['walkable'])[:int(np.prod(shape))].reshape(shape)*np.uint8(255)
            cls.times=saved['times'].copy()
            cls.views=[MapView(matrix.copy(),walkable[i],30,0.,backgrounds[i],method='recorded')
                       for i,matrix in enumerate(saved['matrices'])]

    def prepared_detector(self):
        detector=FlashEvidence(None)
        result=detector.observe(self.images[0],float(self.times[0]),
            SimpleNamespace(align=lambda *unused:self.views[0]),floor_scan=False,ring_search=False)
        self.assertIsNone(result)
        return detector

    def stopped_worker(self,capture=None):
        with patch('legion.warning_scan.threading.Thread.start'):
            scanner=FastWarningScanner(capture or SimpleNamespace(latest=lambda **kwargs:None),None)
        return scanner

    def test_actual_sector_callback_precedes_quick_rings_and_preserves_final_output(self):
        baseline=self.prepared_detector();current=self.prepared_detector()
        at=float(self.times[1]);reference=SimpleNamespace(align=lambda *unused:self.views[1])
        expected=baseline.observe(self.images[1],at,reference,floor_scan=False,ring_search=False)
        order=[];pieces=[]
        original=avoidance.warning_regions
        def rings(*args,**kwargs):
            order.append('rings')
            self.assertEqual(len(pieces),1,'The genuine sector must be available before circle work')
            return original(*args,**kwargs)
        def early(piece,view):
            order.append('sector');pieces.append(piece)
            self.assertIs(view,self.views[1]);self.assertEqual(piece.captured,at)
            self.assertEqual(piece.source,'sector');self.assertTrue(piece.mask[834:838,412:420].all())
            self.assertEqual(len(current.rim_floor),1,'Current clear pixels must not corroborate themselves')
        with patch('legion.warning_scan.warning_regions',side_effect=rings):
            result=current.observe(self.images[1],at,reference,floor_scan=False,ring_search=False,early_evidence=early)
        self.assertEqual(order,['sector','rings'])
        np.testing.assert_array_equal(result,expected)
        self.assertEqual(current.source_observations,baseline.source_observations)
        self.assertEqual(current.source_observations,(('ring',at),))
        self.assertEqual(current.sectors.arc_history,[],'Weak onset must not enter growth history')
        self.assertEqual([item[0] for item in current.rim_floor],list(self.times))

    def test_worker_publishes_during_blocked_rings_then_adds_full_mask_once(self):
        pending=queue.Queue()
        class Capture:
            def latest(self,**kwargs):
                try:return pending.get_nowait()
                except queue.Empty:return None
        scanner=self.stopped_worker(Capture());detector=self.prepared_detector()
        scanner.detector=detector;scanner.reference=SimpleNamespace(align=lambda *unused:self.views[1])
        blocked=threading.Event();release=threading.Event()
        extra=np.zeros_like(self.views[1].walkable);extra[500:520,200:230]=255
        original=detector.observe
        def no_floor(*args,**kwargs):kwargs['floor_scan']=False;return original(*args,**kwargs)
        def rings(*args,**kwargs):
            blocked.set()
            if not release.wait(2):raise RuntimeError('test did not release rings')
            return np.zeros_like(args[1])
        try:
            with patch.object(detector,'observe',side_effect=no_floor), \
                    patch('legion.warning_scan.warning_regions',side_effect=rings), \
                    patch.object(detector.rings,'observe',return_value=extra), \
                    patch('legion.warning_scan.read_health',return_value=None), \
                    patch('legion.warning_scan.boss_bar',return_value=False):
                at=time.monotonic()
                old,matrix,clear=detector.rim_floor[0]
                detector.rim_floor[0]=(at-float(self.times[1]-self.times[0]),matrix,clear)
                pending.put((self.images[1],at));scanner.thread.start()
                self.assertTrue(blocked.wait(2),scanner.error)
                early=scanner.sample(after=at-.01)
                self.assertIsNotNone(early,'A confirmed sector must publish while circle work is blocked')
                self.assertIs(early.native,self.images[1]);self.assertIs(early.image,self.images[1])
                self.assertEqual(early.captured,at);self.assertEqual(early.warning_at,at)
                self.assertEqual(early.source_observations,(('ring',at),))
                self.assertTrue(early.mask[834:838,412:420].all());self.assertFalse(early.mask[510,215])
                self.assertIsNotNone(scanner.warning(after=at-.01))
                self.assertTrue(scanner.warning_ready.is_set())
                with self.assertRaises(ValueError):early.mask.setflags(write=True)
                self.assertEqual(scanner.stats()['frames'],0)
                self.assertEqual(scanner.stats()['confirmed_frames'],1)
                scanner.published.clear();release.set()
                self.assertTrue(scanner.published.wait(2),scanner.error)
                final=scanner.latest_sample
                self.assertTrue(final.mask[834:838,412:420].all());self.assertTrue(final.mask[510,215])
                self.assertEqual(final.captured,at);self.assertFalse(final.retained)
                self.assertEqual(scanner.stats()['frames'],1)
                self.assertEqual(scanner.stats()['confirmed_frames'],1)
                self.assertEqual(scanner.stats()['confirmation_sources'],{'ring':1})
                self.assertEqual(set(scanner.memory.entries),{('sector',at),('ring',at)})
                self.assertEqual(scanner.last_confirmation(),at)
                remembered=scanner.memory.project(self.views[1],at+.1,self.images[1].size)
                self.assertTrue(remembered[510,215]);self.assertTrue(remembered[834:838,412:420].all())
                self.assertIsNone(scanner.memory.project(self.views[1],at+1.200001,self.images[1].size))
                self.assertEqual(sum('Warning timing:' in event for event in scanner.timing_events),1)
        finally:release.set();scanner.close()
        self.assertIsNone(scanner.error)

    def test_publication_rejects_stale_future_stopped_error_panel_and_capture_epoch(self):
        image=self.images[1];view=self.views[1]
        for change in ('stale','future','stop','error','panel-aba','epoch','wrong-source'):
            with self.subTest(change=change):
                scanner=self.stopped_worker();scanner.thread=Mock()
                context=recovery_capture_context(scanner.capture)
                mask=np.zeros_like(view.walkable);mask[800:840,390:420]=255
                at=10.;piece=WarningEvidence('sector',at,mask)
                now=10.2
                if change=='stale':now=10.450001
                if change=='future':now=9.999999
                if change=='stop':scanner.stopped.set()
                if change=='error':scanner.error='failed'
                if change=='panel-aba':scanner.set_panel((0,.4,.4,.7));scanner.set_panel(None)
                if change=='epoch':scanner.capture.clock=object()
                if change=='wrong-source':piece=WarningEvidence('sector',9.9,mask)
                try:
                    with patch('legion.warning_scan.time.monotonic',return_value=now):
                        sample=scanner._publish_early(piece,view,image,image,at,scanner.detector,
                            scanner.memory,None,0,context)
                    self.assertIsNone(sample);self.assertIsNone(scanner.latest_sample)
                    self.assertEqual(scanner.hits,0);self.assertEqual(scanner.memory.entries,{})
                finally:scanner.close()

    def test_panel_change_during_sector_detection_suppresses_early_and_final_publication(self):
        scanner=self.stopped_worker();detector=self.prepared_detector();scanner.detector=detector
        scanner.reference=SimpleNamespace(align=lambda *unused:self.views[1])
        at=time.monotonic();old,matrix,clear=detector.rim_floor[0]
        detector.rim_floor[0]=(at-float(self.times[1]-self.times[0]),matrix,clear)
        frames=[(self.images[1],at)]
        scanner.capture.latest=lambda **kwargs:frames.pop() if frames else None
        original_sector=avoidance.sector_rim_arcs;original_observe=detector.observe
        finished=threading.Event()
        def sector(*args,**kwargs):
            result=original_sector(*args,**kwargs)
            scanner.set_panel((0,.4,.4,.7));scanner.set_panel(None)
            return result
        def observe(*args,**kwargs):
            kwargs['floor_scan']=False
            try:return original_observe(*args,**kwargs)
            finally:finished.set()
        try:
            with patch('legion.avoidance.sector_rim_arcs',side_effect=sector), \
                    patch.object(detector,'observe',side_effect=observe):
                scanner.thread.start();self.assertTrue(finished.wait(2),scanner.error)
                scanner.close()
            self.assertFalse(scanner.published.is_set())
            self.assertEqual(scanner.hits,0);self.assertEqual(scanner.memory.entries,{})
        finally:
            if scanner.thread.is_alive():scanner.close()

    def test_context_loss_after_early_publication_withdraws_source_before_final(self):
        scanner=self.stopped_worker();detector=self.prepared_detector();scanner.detector=detector
        scanner.reference=SimpleNamespace(align=lambda *unused:self.views[1])
        at=time.monotonic();old,matrix,clear=detector.rim_floor[0]
        detector.rim_floor[0]=(at-float(self.times[1]-self.times[0]),matrix,clear)
        frames=[(self.images[1],at)];finished=threading.Event();blocked=threading.Event();release=threading.Event()
        scanner.capture.latest=lambda **kwargs:frames.pop() if frames else None
        original=detector.observe
        def rings(*args,**kwargs):
            self.assertIsNotNone(scanner.latest_sample)
            blocked.set()
            if not release.wait(2):raise RuntimeError('test did not release rings')
            return np.zeros_like(args[1])
        def observe(*args,**kwargs):
            kwargs['floor_scan']=False
            try:return original(*args,**kwargs)
            finally:finished.set()
        try:
            with patch('legion.warning_scan.warning_regions',side_effect=rings), \
                    patch.object(detector,'observe',side_effect=observe):
                scanner.thread.start();self.assertTrue(blocked.wait(2),scanner.error)
                scanner.capture.clock=object()
                self.assertIsNone(scanner.sample())
                self.assertIsNone(scanner.warning())
                self.assertEqual(scanner.evidence(self.views[1],at,self.images[1].size),(None,None))
                self.assertIsNone(scanner.last_confirmation())
                # A context ABA must not republish the invalidated source when
                # the delayed circle stage completes.
                del scanner.capture.clock
                release.set();self.assertTrue(finished.wait(2),scanner.error)
                scanner.close()
            self.assertIsNone(scanner.latest_sample);self.assertIsNone(scanner.latest_warning_sample)
            self.assertEqual(scanner.memory.entries,{})
            self.assertIsNone(scanner.last_confirmation())
            self.assertEqual(scanner.frames,0)
        finally:
            release.set()
            if scanner.thread.is_alive():scanner.close()

    def test_pending_invalidation_restores_prior_geometry_without_renewing_it(self):
        scanner=self.stopped_worker();scanner.thread=Mock()
        image=self.images[1];view=self.views[1]
        old=np.zeros_like(view.walkable);old[500:520,200:230]=255
        fresh=np.zeros_like(old);fresh[800:840,390:420]=255
        scanner.memory.observe(old,view,9.9)
        for kind in ('epoch','stop','error'):
            with self.subTest(kind=kind):
                scanner.stopped.clear();scanner.error=None
                context=recovery_capture_context(scanner.capture)
                with patch('legion.warning_scan.time.monotonic',return_value=10.2):
                    # Reset only the counter for these independent publications.
                    scanner.last_source_observations.clear()
                    sample=scanner._publish_early(WarningEvidence('sector',10.,fresh),view,image,image,10.,
                        scanner.detector,scanner.memory,None,scanner.panel_generation,context)
                self.assertIsNotNone(sample)
                if kind=='epoch':scanner.capture.clock=object()
                elif kind=='stop':scanner.stopped.set()
                else:scanner.error='controlled failure'
                self.assertIsNone(scanner.sample())
                self.assertIsNone(scanner.warning())
                self.assertIsNone(scanner.memory.project(view,11.100001,image.size))
                self.assertEqual(scanner.memory.seen,9.9)
                self.assertEqual(set(scanner.memory.entries),{('warning',9.9)})
        scanner.close()

    def test_worker_error_after_early_evidence_withdraws_published_warning(self):
        scanner=self.stopped_worker();detector=self.prepared_detector();scanner.detector=detector
        scanner.reference=SimpleNamespace(align=lambda *unused:self.views[1])
        at=time.monotonic();old,matrix,clear=detector.rim_floor[0]
        detector.rim_floor[0]=(at-float(self.times[1]-self.times[0]),matrix,clear)
        frames=[(self.images[1],at)]
        scanner.capture.latest=lambda **kwargs:frames.pop() if frames else None
        original=detector.observe
        def observe(*args,**kwargs):kwargs['floor_scan']=False;return original(*args,**kwargs)
        def rings(*args,**kwargs):
            self.assertIsNotNone(scanner.latest_sample)
            raise RuntimeError('controlled ring failure')
        try:
            with patch('legion.warning_scan.warning_regions',side_effect=rings), \
                    patch.object(detector,'observe',side_effect=observe):
                scanner.thread.start();scanner.thread.join(2)
            self.assertFalse(scanner.thread.is_alive());self.assertEqual(scanner.error,'controlled ring failure')
            self.assertIsNone(scanner.sample());self.assertIsNone(scanner.warning())
        finally:scanner.close()

    def test_context_change_while_final_publication_acquires_lock_is_rechecked(self):
        scanner=self.stopped_worker();detector=self.prepared_detector();scanner.detector=detector
        scanner.reference=SimpleNamespace(align=lambda *unused:self.views[1])
        at=time.monotonic();old,matrix,clear=detector.rim_floor[0]
        detector.rim_floor[0]=(at-float(self.times[1]-self.times[0]),matrix,clear)
        frames=[(self.images[1],at)];observed=threading.Event();changed=threading.Event()
        scanner.capture.latest=lambda **kwargs:frames.pop() if frames else None
        original_lock=scanner.lock
        class RacingLock:
            def __enter__(self):
                if threading.current_thread() is scanner.thread and observed.is_set() and not changed.is_set():
                    # The check before lock acquisition saw the old capture.
                    scanner.capture.clock=object();changed.set()
                return original_lock.__enter__()
            def __exit__(self,*args):return original_lock.__exit__(*args)
        scanner.lock=RacingLock();original=detector.observe
        def observe(*args,**kwargs):
            kwargs['floor_scan']=False
            result=original(*args,**kwargs)
            self.assertIsNotNone(scanner.latest_sample)
            observed.set();return result
        try:
            with patch('legion.warning_scan.warning_regions',return_value=np.zeros((693,390),np.uint8)), \
                    patch.object(detector,'observe',side_effect=observe):
                scanner.thread.start();self.assertTrue(changed.wait(2),scanner.error)
                scanner.close()
            self.assertEqual(scanner.frames,0)
            self.assertEqual(scanner.memory.entries,{})
            self.assertIsNone(scanner.memory.seen)
        finally:
            if scanner.thread.is_alive():scanner.close()


if __name__=='__main__':unittest.main()
