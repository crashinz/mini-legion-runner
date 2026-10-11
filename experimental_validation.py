"""Verify evidence for an explicitly requested supervised-test package.

This does not qualify a release or change any recorded test/gate outcome.
"""
import argparse
import json
from pathlib import Path
import sys

import reliability_gate as gate


KNOWN_DETECTOR_FAILURES = frozenset({
    'test_labregan_warning_provenance.LabreganWarningProvenanceTests.test_clint_target_marker_does_not_confirm_before_actual_cone',
    'test_labregan_warning_provenance.LabreganWarningProvenanceTests.test_flint_target_and_blast_trap_do_not_confirm_before_actual_circle',
    'test_labregan_warning_provenance.LabreganWarningProvenanceTests.test_clint_quiet_target_does_not_confirm_as_a_sector',
    'test_moonclaw_labregan_holdouts.MoonclawLabreganHoldoutTests.test_gama_target_and_blast_trap_before_real_warning_remain_quiet',
    'test_moonclaw_labregan_holdouts.MoonclawLabreganHoldoutTests.test_caluso_target_and_blast_trap_before_real_warning_remain_quiet',
    'test_moonclaw_labregan_holdouts.MoonclawLabreganHoldoutTests.test_rudy_target_and_blast_trap_remain_quiet_through_next_real_frame',
})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def reference(path):
    return dict(path=str(Path(path).resolve()), sha256=gate.digest(path))


def bindings(root):
    return dict(runtime=gate.runtime_fingerprint(root), harness=gate.harness_fingerprint(),
        tests=gate.fingerprint(root, ['tests/**/*.py', 'tests/fixtures/**/*', 'tests/fixtures/*']),
        dependencies=gate.dependencies())


def verify_unit(report, current, root):
    require(report.get('source_unchanged') is True, 'Unit sources changed during execution')
    require(report.get('before') == report.get('after'), 'Unit before/after bindings differ')
    for key, value in current.items():
        require(report.get('after', {}).get(key) == value, f'Unit {key} binding is stale')
    for key in ('errors', 'skipped', 'expected_failures', 'unexpected_successes', 'errored_test_method_ids'):
        require(report.get(key) == [], f'Unit {key} must be empty')
    failures = report.get('failures')
    require(isinstance(failures, list), 'Missing unit failure identities')
    require(all(isinstance(name, str) and name.removeprefix('tests.') in KNOWN_DETECTOR_FAILURES
                for name in failures), 'Unrecognized unit failure; experimental packaging denied')
    require(report.get('failed_test_method_ids') == sorted(set(failures)), 'Inconsistent failed method identities')
    successes = report.get('successful_test_method_ids', [])
    require(isinstance(successes, list) and all(isinstance(name, str) for name in successes), 'Missing successful method identities')
    require(len(successes) == len(set(successes)) and not set(successes).intersection(failures), 'Duplicate/conflicting unit outcomes')
    total = report.get('tests_run')
    require(type(total) is int and total > 0 and total == len(successes) + len(set(failures)), 'Incomplete unit outcomes')
    require(report.get('passed') == len(successes) and report.get('failure_entry_count') == len(failures)
            and report.get('error_entry_count') == 0, 'Unit counts do not match outcomes')
    require(report.get('successful') is (not failures), 'Unit success flag contradicts failures')
    discovery = report.get('discovery', {})
    require(Path(discovery.get('start_directory', '')).resolve() == (root/'tests').resolve()
            and discovery.get('pattern') == 'test*.py' and discovery.get('test_cases') == total
            and discovery.get('loader_errors') == [], 'Unit report is not complete test discovery')
    for item in (report.get('log', {}), report['after'].get('reporting_helper', {})):
        path = root / item.get('path', '')
        require(path.is_file() and gate.digest(path) == item.get('sha256'), 'Unit log/helper binding is missing or stale')


def verify_experimental(unit_path, replay_path, root=gate.ROOT):
    root, replay_path = Path(root).resolve(), Path(replay_path).resolve()
    current = bindings(root)
    unit, replay = read(unit_path), read(replay_path)
    verify_unit(unit, current, root)
    require(replay.get('source_unchanged') is True, 'Replay sources changed during execution')
    for key in ('runtime', 'harness', 'dependencies'):
        require(replay.get(key) == current[key], f'Replay {key} binding is stale')
    manifest = gate.load_manifest()
    require(replay.get('manifest_sha256') == gate.digest(gate.MANIFEST)
            and replay.get('profile') == manifest['profile'], 'Replay annotations/profile changed')
    cases = {case['id']: case for case in manifest['cases']}
    trials, repeats = replay.get('trials', []), replay.get('repeats')
    require(type(repeats) is int and repeats > 0 and bool(trials), 'No complete diagnostic trials')
    keys = [(row.get('case'), row.get('trial')) for row in trials]
    selected = {case for case, _ in keys}
    require(selected <= cases.keys() and len(keys) == len(set(keys))
            and set(keys) == {(case, n) for case in selected for n in range(1, repeats+1)}, 'Unknown, duplicate or incomplete diagnostic trials')
    require('ed-van-oct7' in selected and any(not cases[name]['episodes'] for name in selected),
            'Experimental evidence needs Ed Van and a quiet control')
    require(type(replay.get('passed')) is bool and type(replay.get('release_eligible')) is bool,
            'Missing original replay outcome flags')
    raw_refs = []
    for row in trials:
        case = cases[row['case']]
        require(replay.get('recordings', {}).get(case['file']) == case['sha256'], 'Recording digest differs from manifest')
        folder = replay_path.parent / row['case'] / str(row['trial'])
        request_path, result_path = folder/'request.json', folder/'result.json'
        request, result = read(request_path), read(result_path)
        require(request.get('case') == case and request.get('profile') == manifest['profile'], 'Raw trial request does not match manifest')
        # replay_reactions deliberately records the basename, not the full path.
        require(Path(request.get('video', '')).name == case['file'] and result.get('source') == case['file'], 'Raw result is for a different recording')
        for field, profile_key in (('feed_max_fps', 'max_fps'), ('source_delay', 'source_delay'),
                ('native_size', 'native_size'), ('live_diagnostics', 'live_diagnostics')):
            require(result.get(field) == manifest['profile'].get(profile_key), f'Raw trial {field} profile differs')
        # Reports serialize interval tuples as lists; compare the same JSON form.
        evaluated = json.loads(json.dumps(gate.check_trial(result, case)))
        require(all(row.get(key) == value for key, value in evaluated.items()), 'Saved score differs from raw trial evidence')
        require(not evaluated['errors'] and not evaluated['guard_failures'] and not evaluated['coverage_failures'],
                'Replay worker/input/guard/coverage failure; experimental packaging denied')
        raw_refs.append(dict(case=row['case'], trial=row['trial'], request=reference(request_path), result=reference(result_path)))
    require(replay['passed'] is (all(row['passed'] for row in trials)
            and not replay.get('comparison', {}).get('regressions')), 'Replay success flag contradicts recorded outcomes')
    require(current == bindings(root), 'Sources changed during experimental verification')
    return dict(kind='Experimental supervised-test packaging only', experimental_packaging_allowed=True,
        release_eligible=False, unit_report=reference(unit_path), replay_report=reference(replay_path),
        bindings=current, unit=dict(tests_run=unit['tests_run'], passed=unit['passed'], failures=unit['failures'],
            errors=unit['errors'], skipped=unit['skipped'], successful=unit['successful']),
        replay=dict(passed=replay['passed'], release_eligible=replay['release_eligible'],
            repeats=repeats, selected_cases=sorted(selected), trials=trials), raw_trials=raw_refs,
        limits=['Known detector counterexamples remain failures. Late/missing warnings and unnecessary movement remain disclosed; no scores or annotations are changed.',
            'Recorded simulated inputs do not prove Android movement, party clearance, damage avoidance, or unattended reliability.',
            'Only the listed diagnostic cases were required. This is not the complete repeated release gate.',
            'Recording hashes are inherited from the source-bound gate run; videos are not decoded or rehashed by packaging.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit-report', required=True, type=Path)
    parser.add_argument('--replay-report', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        receipt = verify_experimental(args.unit_report, args.replay_report)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf8')
        print('EXPERIMENTAL supervised-test package only; release gate has NOT been qualified.')
        print(json.dumps(dict(unit=receipt['unit'], replay=receipt['replay']), indent=2))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f'Experimental evidence rejected: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
