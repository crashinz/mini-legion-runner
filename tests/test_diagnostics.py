import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from legion.diagnostics import FightDiagnostics
from legion.avoidance import AvoidanceObserver
from test_avoidance import scene,PANEL


class DiagnosticTests(unittest.TestCase):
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
