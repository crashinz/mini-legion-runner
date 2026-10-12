import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import reliability_gate as gate


class ReliabilityGateTests(unittest.TestCase):
    def manifest(self):
        return dict(schema=1, release_repeats=3, profile={}, cases=[dict(
            id='example', file='video.mp4', sha256='a'*64, start=10, end=14,
            episodes=[dict(onset=[11,11.1], end=14)])])

    def test_release_manifest_contains_original_dungeons_and_moonclaw_controls(self):
        data=gate.load_manifest()
        self.assertEqual({c.get('catalog_id','S_f1002')[-5:] for c in data['cases']}, {'f1001','f1002','f1003','f1004'})
        moonclaw={c['id']:c for c in data['cases'] if c.get('catalog_id','')[-5:]=='f1004'}
        self.assertEqual(set(moonclaw),{'moonclaw-grom-oct11','moonclaw-caluso-oct11','moonclaw-quiet-oct11',
                                       'rudy-second-213158','rudy-quiet-213158','duke-215129'})
        self.assertTrue(moonclaw['moonclaw-grom-oct11']['episodes'])
        self.assertTrue(moonclaw['moonclaw-caluso-oct11']['episodes'])
        self.assertEqual(moonclaw['moonclaw-quiet-oct11']['episodes'],[])
        self.assertEqual(moonclaw['rudy-quiet-213158']['episodes'],[])
        self.assertEqual(moonclaw['rudy-second-213158']['episodes'],[dict(onset=[542.6,542.9],end=545.4)])
        self.assertEqual(moonclaw['duke-215129']['episodes'],[dict(onset=[115.8,116.8],end=118.4)])
        self.assertTrue(any(not c['episodes'] for c in data['cases']))
        self.assertTrue(data['profile']['direct_hold'])
        self.assertTrue(data['profile']['live_diagnostics'])

    def test_manifest_rejects_empty_duplicate_and_outside_annotations(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'cases.json'
            variants=[]
            empty=self.manifest();empty['cases']=[];variants.append(empty)
            duplicate=self.manifest();duplicate['cases']*=2;variants.append(duplicate)
            outside=self.manifest();outside['cases'][0]['episodes'][0]['end']=15;variants.append(outside)
            for data in variants:
                path.write_text(json.dumps(data),encoding='utf8')
                with self.assertRaises(ValueError):gate.load_manifest(path)

    def report(self):
        return dict(passed=True, release_eligible=True, manifest_sha256='manifest', profile={},
            runtime={'sha256':'runtime'}, harness={'sha256':'harness'}, repeats=3,dependencies={'version':'test'},
            comparison=dict(regressions=[],baseline_runtime='previous',baseline_report_sha256='baseline-report'),
            trials=[dict(case='example',trial=n,passed=True) for n in (1,2,3)])

    def test_packaging_rejects_stale_source_incomplete_duplicate_or_failed_reports(self):
        good=self.report()
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(gate,'load_manifest',return_value=self.manifest()), \
                patch.object(gate,'digest',return_value='manifest'), \
                patch.object(gate,'runtime_fingerprint',return_value={'sha256':'runtime'}), \
                patch.object(gate,'dependencies',return_value={'version':'test'}), \
                patch.object(gate,'harness_fingerprint',return_value={'sha256':'harness'}):
            path=Path(directory)/'report.json'
            path.write_text(json.dumps(good));self.assertEqual(gate.verify_report(path),good)
            variants=[]
            row=copy.deepcopy(good);row['runtime']['sha256']='old';variants.append(row)
            row=copy.deepcopy(good);row['harness']['sha256']='old';variants.append(row)
            row=copy.deepcopy(good);row['trials'].pop();variants.append(row)
            row=copy.deepcopy(good);row['trials'].append(row['trials'][0]);variants.append(row)
            row=copy.deepcopy(good);row['trials'][0]['passed']=False;variants.append(row)
            row=copy.deepcopy(good);row['release_eligible']=False;variants.append(row)
            row=copy.deepcopy(good);row['dependencies']={};variants.append(row)
            row=copy.deepcopy(good);row.pop('comparison');variants.append(row)
            row=copy.deepcopy(good);row['comparison']['regressions']=['new failure'];variants.append(row)
            for row in variants:
                path.write_text(json.dumps(row))
                with self.assertRaises(ValueError):gate.verify_report(path)

    def test_feed_must_finish_observations_cover_bounds_and_drop_no_frames(self):
        case=self.manifest()['cases'][0]
        result=dict(clip_start=10,clip_end=14,checks=[{'seconds':i} for i in range(5)],recording_feed=dict(
            completed=True,source_coverage_complete=True,published=80,skipped_late=0))
        with patch('reaction_benchmark.evaluate',return_value={'passed':True}):
            self.assertTrue(gate.check_trial(result,case)['passed'])
            for field,value in [('completed',False),('source_coverage_complete',False),('published',0),('skipped_late',1),('error','decode failed')]:
                row=copy.deepcopy(result);row['recording_feed'][field]=value
                self.assertFalse(gate.check_trial(row,case)['passed'])
            row=copy.deepcopy(result);row['checks']=[]
            self.assertFalse(gate.check_trial(row,case)['passed'])
            row=copy.deepcopy(result);row['checks']=[{'seconds':.2}]
            self.assertFalse(gate.check_trial(row,case)['passed'])

    def test_baseline_cannot_excuse_failure_or_different_conditions(self):
        old=self.report();new=copy.deepcopy(old);new['trials'][0]['passed']=False
        self.assertEqual(gate.compare(new,old)['regressions'],[dict(case='example',trial=1,reasons=['Previously passing case failed'])])
        old['trials'][0]['passed']=False
        self.assertEqual(gate.compare(new,old)['regressions'],[])
        self.assertFalse(new['trials'][0]['passed'])
        old['profile']={'different':True}
        with self.assertRaises(ValueError):gate.compare(new,old)

    def test_quiet_window_rejects_a_ground_tap_that_satisfies_a_coarse_episode(self):
        case=next(c for c in gate.load_manifest()['cases'] if c['id']=='sareal-second-oct10')
        result=dict(clip_start=68,clip_end=88,inputs=[dict(kind='tap',seconds=2,purpose='escape')],
            scanner=dict(frames=200,checks_per_second=10),
            checks=[{'seconds':i} for i in range(21)],recording_feed=dict(
                completed=True,source_coverage_complete=True,published=300,skipped_late=0))
        report=gate.check_trial(result,case)
        self.assertTrue(report['episodes'][0]['passed'])
        self.assertFalse(report['passed'])
        self.assertEqual(report['coverage_failures'],['Unexpected movement during reviewed quiet interval 68-80'])

    def test_already_failing_case_cannot_hide_new_movement_or_a_missing_response(self):
        old=self.report();new=copy.deepcopy(old)
        for report in (old,new):
            report['trials'][0].update(passed=False,episodes=[{'first_input':11.7}])
        new['trials'][0].update(episodes=[{'first_input':None}],
            unexpected_directional_intervals=[[14,15]])
        reasons=gate.compare(new,old)['regressions'][0]['reasons']
        self.assertIn('Previously observed response missing',reasons)
        self.assertIn('More directional movement outside allowed windows',reasons)

    def test_no_trial_can_run_with_unknown_selection_or_changed_recording(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(gate,'load_manifest',return_value=self.manifest()), \
                patch.object(gate.subprocess,'run') as execute:
            root=Path(directory)
            for selection in ([],['unknown']):
                with self.assertRaises(ValueError):gate.run_gate(root,root/'out',cases=selection)
            (root/'video.mp4').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Recording content changed'):
                gate.run_gate(root,root/'out')
            execute.assert_not_called()

    def test_partial_source_tree_cannot_fall_back_to_current_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'requirements.txt').write_text('anything')
            with self.assertRaisesRegex(ValueError,'Incomplete runtime'):
                gate.runtime_fingerprint(root)


if __name__=='__main__':unittest.main()
