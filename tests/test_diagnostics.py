import json
import queue
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from legion.diagnostics import FightDiagnostics
from legion.avoidance import AvoidanceObserver
from test_avoidance import scene,PANEL


class DiagnosticTests(unittest.TestCase):
    def recorder_without_worker(self):
        recorder=FightDiagnostics.__new__(FightDiagnostics)
        recorder.boss=1;recorder.run_id='test';recorder.error=None
        recorder.last_sample=0;recorder.pending=queue.Queue(maxsize=2)
        return recorder

    def test_warning_sampling_is_faster_but_clear_frames_remain_throttled(self):
        recorder=self.recorder_without_worker()
        with patch('legion.diagnostics.time.monotonic',return_value=.12):
            recorder.offer(None,dict(state='clear'))
            self.assertTrue(recorder.pending.empty())
            recorder.offer(None,dict(state='checking'))
            self.assertEqual(recorder.pending.qsize(),1)
        with patch('legion.diagnostics.time.monotonic',return_value=.15):
            recorder.offer(None,dict(state='candidate'))
            self.assertEqual(recorder.pending.qsize(),1)

    def test_actual_drag_bypasses_interval_and_replaces_old_sample_when_busy(self):
        recorder=self.recorder_without_worker()
        recorder.pending.put((None,dict(state='oldest')))
        recorder.pending.put((None,dict(state='previous')))
        with patch('legion.diagnostics.time.monotonic',return_value=.01):
            recorder.offer(None,dict(state='candidate',drags_sent=1))
        self.assertEqual(recorder.pending.get()[1]['state'],'previous')
        self.assertEqual(recorder.pending.get()[1]['drags_sent'],1)

    def test_stale_detection_explains_unconfirmed_warning(self):
        observer=AvoidanceObserver(PANEL)
        observer.update(scene(),0)
        self.assertEqual(observer.update(scene('circle'),3).state,'checking')
        self.assertGreater(observer.diagnostic['warning_area'],2500)
        self.assertTrue(observer.diagnostic['near_party'])
        self.assertFalse(observer.diagnostic['temporal_fresh'])
        self.assertEqual(observer.diagnostic['frame_gap_seconds'],3)

    def test_local_samples_are_bounded_and_include_actual_input_count(self):
        with tempfile.TemporaryDirectory() as root:
            recorder=FightDiagnostics(Path(root),2,limit=2)
            # Synchronous worker input in this test avoids queue-drop timing.
            for index in range(5):
                recorder.pending.put((scene(),dict(taps_sent=index)))
            recorder.close()
            self.assertFalse(recorder.worker.is_alive())
            self.assertIsNone(recorder.error)
            self.assertEqual(len(list(Path(root).rglob('*.png'))),2)
            from PIL import Image
            saved=Image.open(next(Path(root).rglob('*.png')))
            self.assertEqual(saved.size,scene().size)
            self.assertEqual(saved.tobytes(),scene().tobytes())
            data=[json.loads(p.read_text()) for p in Path(root).rglob('*.json')]
            self.assertEqual(sorted(d['taps_sent'] for d in data),[3,4])

    def test_snapshot_disk_failure_does_not_fail_combat(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'file';path.write_text('not a directory')
            recorder=FightDiagnostics(path,1)
            recorder.offer(scene(),dict(state='clear'))
            recorder.close()
            self.assertIsNotNone(recorder.error)
