"""Recorded recovery-only compact warning and source-context controls."""
import copy,hashlib,time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import cv2,numpy as np
from PIL import Image
from legion import warning_scan as scan,avoidance
from legion.navigation import MapView
TIMES=[];IMAGES={};VIEWS={};RESULTS={};EXPERIMENT=True
with np.load(Path(__file__).parent/'fixtures/ed-van-compact-recovery.npz',allow_pickle=False) as data:
    TIMES=list(map(float,data['times']))
    for i,at in enumerate(TIMES):
        IMAGES[at]=Image.fromarray(data[f'image_{i}'])
        if i in (0,3):VIEWS[at]=MapView(data[f'matrix_{i}'],data[f'walkable_{i}'],0,0,data[f'background_{i}'])

def sequence(times=TIMES,mapped=(True,False,False,True),panels=None,wrong_pose=False,resize=False):
    detector=scan.FlashEvidence(None);rows=[]
    for i,at in enumerate(times):
        image=IMAGES[TIMES[i]];view=copy.deepcopy(VIEWS.get(TIMES[i])) if mapped[i] else None
        if wrong_pose and i==0:view.screen_to_map[:,2]+=10000
        if resize and i==3:
            image=image.resize((image.width+2,image.height));view.background=cv2.resize(view.background,image.size)
            view.walkable=cv2.resize(view.walkable,image.size,interpolation=cv2.INTER_NEAREST)
        if panels is not None:detector.panel=panels[i]
        before=time.perf_counter()
        mask=detector.observe(image,at,SimpleNamespace(align=lambda *args:view),floor_scan=False,ring_search=False)
        elapsed=time.perf_counter()-before
        pixels=0 if mask is None else int(np.count_nonzero(mask))
        rows.append(dict(source=at,pixels=pixels,observations=detector.source_observations,
            recovery_used=getattr(detector,'recovery_used',False),seconds=elapsed,
            roi_pixels=0 if mask is None else int(np.count_nonzero(mask[858:866,412:420])),
            hash=None if mask is None else hashlib.sha256(mask.tobytes()).hexdigest()))
    return detector,rows,mask


class PolicyTests(unittest.TestCase):
    def test_recorded_genuine_floor_and_original_source(self):
        detector,rows,mask=sequence();RESULTS['recorded']=rows
        if EXPERIMENT:
            self.assertGreater(rows[-1]['pixels'],0);self.assertEqual(rows[-1]['roi_pixels'],64)
            self.assertEqual(detector.source_observations,(('ring',TIMES[-1]),))
            self.assertEqual([p.captured for p in detector.evidence_masks],[TIMES[-1]])
            # Pixel output is asserted here; no artifacts are written by tests.
        else:self.assertEqual(rows[-1]['pixels'],0)

    def test_no_outage_cannot_use_old_floor(self):
        # Only the two genuinely registered source images, no failed observation.
        detector=scan.FlashEvidence(None)
        for at in (TIMES[0],TIMES[-1]):
            mask=detector.observe(IMAGES[at],at,SimpleNamespace(align=lambda *a:VIEWS[at]),floor_scan=False,ring_search=False)
        self.assertFalse(getattr(detector,'recovery_used',False));self.assertIsNone(mask)

    def test_expired_history_rejects(self):
        _,rows,_=sequence(times=[TIMES[0]-.2,*TIMES[1:]])
        self.assertEqual(rows[-1]['pixels'],0)

    def test_future_history_rejects(self):
        _,rows,_=sequence(times=[TIMES[-1]+.1,*TIMES[1:]])
        self.assertEqual(rows[-1]['pixels'],0)

    def test_outage_duplicate_source_rejects(self):
        _,rows,_=sequence(times=[TIMES[0],TIMES[1],TIMES[-1],TIMES[-1]])
        self.assertEqual(rows[-1]['pixels'],0)

    def test_world_unrelated_clear_rejects(self):
        _,rows,_=sequence(wrong_pose=True);self.assertEqual(rows[-1]['pixels'],0)

    def test_viewport_change_rejects(self):
        _,rows,_=sequence(resize=True);self.assertEqual(rows[-1]['pixels'],0)

    def test_panel_aba_resets_recovery(self):
        _,rows,_=sequence(panels=[None,(.1,.1,.2,.2),None,None])
        self.assertEqual(rows[-1]['pixels'],0)

    def test_recovery_consumed_once(self):
        detector,_,_=sequence()
        if not EXPERIMENT:return
        calls=[];original=scan.warning_regions
        def watched(*args,**kwargs):calls.append(kwargs.get('ring_recovery_before'));return original(*args,**kwargs)
        with patch.object(scan,'warning_regions',side_effect=watched):
            detector.observe(IMAGES[TIMES[-1]],TIMES[-1]+.0666667,SimpleNamespace(align=lambda *a:VIEWS[TIMES[-1]]),floor_scan=False,ring_search=False)
        self.assertTrue(calls);self.assertTrue(all(v is None for v in calls))

    def test_existing_target_exclusion_cannot_supply_recovery(self):
        with patch.object(avoidance,'target_marker_pixels',side_effect=lambda rgb,*a,**kw:np.ones(rgb.shape[:2],bool)):
            _,rows,_=sequence()
        self.assertEqual(rows[-1]['pixels'],0)

    def worker(self,change=None,during=False):
        frames=list(enumerate(TIMES));state={};capture=SimpleNamespace(clock=object(),connection=object(),fallback=None,reconnections=0)
        def latest(after=0):
            if not frames:state['scanner'].stopped.set();return None
            i,at=frames.pop(0)
            if i==0 and change=='selection':capture.clock=object();capture.reconnections+=1
            if i==2 and change=='panel':state['scanner'].set_panel((.1,.1,.2,.2));state['scanner'].set_panel(None)
            if i==2 and change=='capture':capture.clock=object();capture.reconnections+=1
            return IMAGES[at],at
        capture.latest=latest
        with patch.object(scan.threading.Thread,'start'):
            scanner=scan.FastWarningScanner(capture,None)
        state['scanner']=scanner;scanner.thread=Mock();scanner.detector.executor=None
        def align(image,at,*args):
            if during and at==TIMES[-1]:capture.clock=object();capture.reconnections+=1
            return VIEWS.get(at)
        scanner.reference=SimpleNamespace(align=align)
        original=scanner.detector.observe
        def quick(*args,**kwargs):kwargs['floor_scan']=False;kwargs['ring_search']=False;return original(*args,**kwargs)
        try:
            with patch.object(scanner.detector,'observe',side_effect=quick),patch.object(scan,'read_health',return_value=None),patch.object(scan,'boss_bar',return_value=None):scanner._run()
            self.assertIsNone(scanner.error)
            return scanner.hits,scanner.frames,len(getattr(scanner.detector,'recovery_floor',[]))
        finally:scanner.close()

    def test_worker_panel_generation_aba(self):
        hits,_,_=self.worker('panel');self.assertEqual(hits,0)

    def test_worker_capture_reconnect(self):
        hits,_,_=self.worker('capture');self.assertEqual(hits,0)

    def test_worker_reconnect_during_selection_cannot_seed_old_clear(self):
        hits,_,_=self.worker('selection');self.assertEqual(hits,0)

    def test_worker_reconnect_during_registration_discards_recovery(self):
        hits,frames,history=self.worker(during=True);self.assertEqual(hits,0)
        if EXPERIMENT:self.assertEqual(frames,3);self.assertEqual(history,0)


if __name__=='__main__':unittest.main()
