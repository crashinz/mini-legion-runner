import copy
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import experimental_validation as experimental
import reliability_gate as gate


class ExperimentalValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root/'tests').mkdir()
        self.unit_path, self.replay_path = self.root/'unit.json', self.root/'timing'/'summary.json'
        self.manifest_path = self.root/'manifest.json'
        self.profile = dict(max_fps=20, source_delay=.18, native_size=[900,1600], live_diagnostics=True, direct_hold=True)
        self.cases = [dict(id=name, file='recording.mp4', sha256='a'*64, start=0, end=2,
            episodes=episodes) for name,episodes in (
                ('ed-van-oct7',[dict(onset=[.2,.3],end=1.9)]), ('quiet',[]))]
        self.manifest = dict(schema=1,release_repeats=3,profile=self.profile,cases=self.cases)
        self.write(self.manifest_path,self.manifest)
        self.current = {key:{'sha256':key} for key in ('runtime','harness','tests','dependencies')}
        helper, log = self.root/'unit_helper.py', self.root/'unit.log'
        helper.write_text('# source-bound unit writer');log.write_text('One known failure retained')
        bound = dict(self.current,reporting_helper=dict(path=helper.name,sha256=gate.digest(helper)))
        known = sorted(experimental.KNOWN_DETECTOR_FAILURES)[0]
        self.unit = dict(tests_run=2,passed=1,failures=[known],failed_test_method_ids=[known],
            successful_test_method_ids=['test_good.Example.test_safety'],errored_test_method_ids=[],
            failure_entry_count=1,error_entry_count=0,errors=[],skipped=[],expected_failures=[],unexpected_successes=[],
            successful=False,source_unchanged=True,before=copy.deepcopy(bound),after=copy.deepcopy(bound),
            discovery=dict(start_directory=str(self.root/'tests'),pattern='test*.py',test_cases=2,loader_errors=[]),
            log=dict(path=log.name,sha256=gate.digest(log)))
        self.results = {}
        for case in self.cases:
            self.results[case['id']] = dict(source='recording.mp4',clip_start=0,clip_end=2,
                feed_max_fps=20,source_delay=.18,native_size=[900,1600],live_diagnostics=True,
                inputs=[dict(kind='swipe',seconds=1.2,duration=100,x1=0,y1=0,x2=100,y2=0)] if case['episodes'] else [],
                checks=[dict(seconds=t) for t in (0,.5,1,1.5,2)],
                recording_feed=dict(completed=True,source_coverage_complete=True,published=40,skipped_late=0),
                scanner=dict(frames=20,checks_per_second=10),map_tracker={},guard_failures=[])
        self.replay = dict(passed=False,release_eligible=False,runtime=self.current['runtime'],
            harness=self.current['harness'],dependencies=self.current['dependencies'],source_unchanged=True,
            manifest_sha256=gate.digest(self.manifest_path),profile=self.profile,repeats=1,
            recordings={'recording.mp4':'a'*64},trials=[])
        self.rescore()
        self.stack = ExitStack();self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(experimental,'bindings',return_value=self.current))
        self.stack.enter_context(patch.object(gate,'MANIFEST',self.manifest_path))
        self.stack.enter_context(patch.object(gate,'load_manifest',return_value=self.manifest))

    @staticmethod
    def write(path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value),encoding='utf8')

    def rescore(self):
        self.replay['trials'] = [dict(gate.check_trial(self.results[case['id']],case),case=case['id'],trial=1)
            for case in self.cases]

    def verify(self):
        self.write(self.unit_path,self.unit);self.write(self.replay_path,self.replay)
        for case in self.cases:
            folder=self.replay_path.parent/case['id']/'1'
            self.write(folder/'request.json',dict(case=case,profile=self.profile,video='C:/recording.mp4'))
            self.write(folder/'result.json',self.results[case['id']])
        return experimental.verify_experimental(self.unit_path,self.replay_path,self.root)

    def test_known_failure_and_late_or_missing_warning_remain_failed(self):
        for actions in (self.results['ed-van-oct7']['inputs'],[]):
            with self.subTest(missing=not actions):
                self.results['ed-van-oct7']['inputs']=actions;self.rescore()
                receipt=self.verify()
                self.assertTrue(receipt['experimental_packaging_allowed'])
                self.assertFalse(receipt['release_eligible'])
                self.assertFalse(receipt['unit']['successful'])
                self.assertEqual(receipt['unit']['failures'],self.unit['failures'])
                self.assertFalse(receipt['replay']['passed'])
                self.assertFalse(receipt['replay']['trials'][0]['episodes'][0]['passed'])
                self.assertFalse(json.loads(self.replay_path.read_text())['passed'])

    def test_unknown_failures_bad_outcomes_and_incomplete_discovery_are_rejected(self):
        original=copy.deepcopy(self.unit)
        edits=[('failures',['test_safety.Guard.test_no_input']),('errors',['broken']),('skipped',['skipped']),
            ('unexpected_successes',['surprise']),('expected_failures',['hidden']),('successful',True),
            ('tests_run',1),('successful_test_method_ids',[]),('source_unchanged',False)]
        for key,value in edits:
            with self.subTest(key=key):
                self.unit=copy.deepcopy(original);self.unit[key]=value
                with self.assertRaises(ValueError):self.verify()
        self.unit=copy.deepcopy(original);self.unit['discovery']['pattern']='test_subset.py'
        with self.assertRaises(ValueError):self.verify()

    def test_stale_unit_or_replay_bindings_cannot_be_waived(self):
        unit,replay=copy.deepcopy(self.unit),copy.deepcopy(self.replay)
        for location in ('before','after','replay'):
            for key in ('runtime','harness','dependencies')+(() if location=='replay' else ('tests',)):
                with self.subTest(location=location,key=key):
                    self.unit,self.replay=copy.deepcopy(unit),copy.deepcopy(replay)
                    target=self.replay if location=='replay' else self.unit[location]
                    target[key]={'sha256':'stale'}
                    with self.assertRaises(ValueError):self.verify()

    def test_worker_guard_coverage_and_unreleased_contact_are_rejected(self):
        original=copy.deepcopy(self.results)
        for failure in ('worker','guard','coverage','contact','gap','quiet-window'):
            with self.subTest(failure=failure):
                self.results=copy.deepcopy(original);self.cases[0].pop('forbidden_windows',None)
                result=self.results['ed-van-oct7']
                if failure=='worker':result['scanner']['error']='scanner failed'
                elif failure=='guard':result['guard_failures']=['stale input']
                elif failure=='coverage':result['recording_feed']['completed']=False
                elif failure=='gap':result['checks']=[dict(seconds=0)]
                elif failure=='quiet-window':self.cases[0]['forbidden_windows']=[[1,1.5]]
                else:result['inputs']=[dict(kind='joystick_contact',seconds=1.2,action=0,x=0,y=0)]
                self.rescore()
                with self.assertRaisesRegex(ValueError,'worker/input/guard/coverage'):self.verify()

    def test_missing_quiet_case_duplicate_or_unknown_trial_are_rejected(self):
        original=copy.deepcopy(self.replay)
        for kind in ('missing-quiet','duplicate','unknown','repeat-hole'):
            with self.subTest(kind=kind):
                self.replay=copy.deepcopy(original)
                if kind=='missing-quiet':self.replay['trials'].pop()
                elif kind=='duplicate':self.replay['trials'].append(self.replay['trials'][0])
                elif kind=='unknown':self.replay['trials'][1]['case']='unknown'
                else:self.replay['repeats']=2
                with self.assertRaises(ValueError):self.verify()

    def test_report_cannot_hide_raw_result_failure_or_profile_change(self):
        self.verify()
        result_path=self.replay_path.parent/'ed-van-oct7'/'1'/'result.json'
        for key,value in (('source_delay',0),('source','other.mp4'),('inputs',[])):
            with self.subTest(key=key):
                result=copy.deepcopy(self.results['ed-van-oct7']);result[key]=value;self.write(result_path,result)
                with self.assertRaises(ValueError):experimental.verify_experimental(self.unit_path,self.replay_path,self.root)

    def test_normal_release_verifier_still_rejects_this_diagnostic(self):
        self.verify()
        with self.assertRaisesRegex(ValueError,'failed or only a diagnostic subset'):
            gate.verify_report(self.replay_path,self.root)


class SmokeStartupTests(unittest.TestCase):
    def test_smoke_initialization_schedules_no_device_or_hotkey_work(self):
        import app
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            stack.enter_context(patch.object(app.tk.Tk,'__init__',return_value=None))
            for name in ('title','geometry','minsize','configure','_style','_build','log','protocol'):
                stack.enter_context(patch.object(app.App,name))
            stack.enter_context(patch.object(app,'load',return_value={}))
            stack.enter_context(patch.object(app,'data_dir',return_value=Path(directory)))
            stack.enter_context(patch.object(app,'History',return_value=SimpleNamespace(error=None)))
            schedule=stack.enter_context(patch.object(app.App,'after'))
            hotkeys=stack.enter_context(patch.object(app.App,'_hotkeys'))
            devices=stack.enter_context(patch.object(app.App,'find_devices'))
            capture=stack.enter_context(patch.object(app.App,'capture'))
            for smoke in (False,True):
                with self.subTest(smoke=smoke),patch.object(app.sys,'argv',['app.py']+(['--smoke-test'] if smoke else [])):
                    schedule.reset_mock();hotkeys.reset_mock()
                    instance=app.App()
                    callbacks=[call.args[1] for call in schedule.call_args_list]
                    self.assertEqual(devices in callbacks,not smoke)
                    self.assertEqual(hotkeys.called,not smoke)
                    self.assertNotIn(capture,callbacks)
                    devices.assert_not_called();capture.assert_not_called()
                    self.assertFalse(instance.running)


if __name__=='__main__':unittest.main()
