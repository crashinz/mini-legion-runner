"""Offline release checks. Never connects to LDPlayer or spends dungeon tickets.

The same tracked harness can replay a candidate and a historical source tree.
Full, repeated success is required for packaging; a selected-case run is research.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'reliability_cases.json'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fingerprint(root, patterns):
    files = sorted({p for pattern in patterns for p in root.glob(pattern) if p.is_file()})
    if not files:
        raise ValueError('No source files found')
    rows = {p.relative_to(root).as_posix(): digest(p) for p in files}
    return dict(sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(), files=rows)


def runtime_fingerprint(root):
    for name in ('legion/__init__.py','legion/engine.py','legion/config.py','app.py'):
        if not (root/name).is_file():raise ValueError(f'Incomplete runtime source tree: {name}')
    return fingerprint(root, ['app.py', 'legion/*.py', 'assets/**/*', 'GUIDE.html', 'requirements.txt'])


def harness_fingerprint():
    return fingerprint(ROOT, ['reliability_gate.py', 'reliability_cases.json', 'reaction_benchmark.py',
                              'replay_reactions.py', 'build.ps1', 'experimental_validation.py'])


def dependencies():
    return dict(python=sys.version, packages={n: importlib.metadata.version(n)
        for n in ('numpy', 'Pillow', 'av', 'opencv-python-headless', 'numexpr')})


def load_manifest(path=MANIFEST):
    data = json.loads(Path(path).read_text(encoding='utf8'))
    if data.get('schema') != 1 or not data.get('cases') or data.get('release_repeats', 0) < 3:
        raise ValueError('A release suite requires cases and at least three repeats')
    ids = [case['id'] for case in data['cases']]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate case identifiers')
    for case in data['cases']:
        if Path(case['file']).name != case['file'] or len(case['sha256']) != 64:
            raise ValueError('Case requires a filename and content hash')
        if not 0 <= case['start'] < case['end'] or not math.isfinite(case['end']):
            raise ValueError('Invalid clip bounds')
        for episode in case['episodes']:
            lo, hi = episode['onset']
            if not case['start'] <= lo <= hi <= episode['end'] <= case['end']:
                raise ValueError('Warning annotation outside clip')
    return data


def check_trial(result, case):
    from reaction_benchmark import evaluate, movement_evidence
    report = evaluate(result, case['episodes'], case.get('reaction_limit', .5))
    if case.get('annotation_kind') == 'before-solid':
        report['criterion'] = 'Directional dispatch at least 0.25 s before coarsely reviewed solid fill; not first-flash latency'
        for episode in report['episodes']:
            episode['scenario_start'] = episode.pop('onset_interval')[0]
            episode.pop('delay_interval')
            episode['dispatch_deadline'] = case['solid_at'] - .25
    feed = result.get('recording_feed', {})
    failures = []
    points,_,_,_ = movement_evidence(result.get('inputs',result.get('taps',[])),case['start'],case['end'])
    for low,high in case.get('forbidden_windows', []):
        if (any(a < high and b > low for a,b in report.get('directional_intervals', [])) or
                any(low <= at < high and purpose != 'fight' for at,purpose in points)):
            failures.append(f'Unexpected movement during reviewed quiet interval {low}-{high}')
    if not feed.get('completed') or not feed.get('source_coverage_complete'):
        failures.append('Recording did not cover the complete requested interval')
    if feed.get('error') or not feed.get('published'):
        failures.append('Recording feed failed or published no frames')
    if feed.get('skipped_late', 0):
        failures.append('Playback skipped source frames; timing trial is invalid')
    if not result.get('checks'):
        failures.append('No production observation checks completed')
    observed = sorted({c['seconds'] for c in result.get('checks', [])
                       if isinstance(c.get('seconds'), (int,float)) and math.isfinite(c['seconds'])})
    duration = case['end']-case['start']
    # Cover the producer AND consumer: a full feed cannot excuse a stalled
    # planner that never inspected a later warning or quiet interval.
    gaps = ([observed[0]] + [b-a for a,b in zip(observed,observed[1:])] + [duration-observed[-1]]) if observed else [duration]
    report['maximum_observation_gap'] = round(max(gaps),3)
    if max(gaps)>1.0:
        failures.append('Production observations have a gap over one second (including clip boundaries)')
    if result.get('clip_start') != case['start'] or result.get('clip_end') != case['end']:
        failures.append('Replay bounds differ from the manifest')
    report['coverage_failures'] = failures
    report['passed'] = report['passed'] and not failures
    return report


def compare(candidate, baseline):
    """Baseline failures never waive an absolute acceptance requirement."""
    if (candidate['manifest_sha256'] != baseline['manifest_sha256'] or
            candidate['profile'] != baseline['profile'] or
            candidate['harness']['sha256'] != baseline['harness']['sha256'] or
            candidate.get('dependencies') != baseline.get('dependencies') or
            candidate['repeats'] != baseline['repeats']):
        raise ValueError('Baseline uses different annotations, harness, profile, or repeat count')
    old = {(r['case'], r['trial']): r for r in baseline['trials']}
    regressions = []
    for row in candidate['trials']:
        prior = old.get((row['case'], row['trial']))
        if prior is None:
            raise ValueError('Baseline has incomplete case coverage')
        reasons=[]
        if prior['passed'] and not row['passed']:reasons.append('Previously passing case failed')
        old_episodes=prior.get('episodes',[]);new_episodes=row.get('episodes',[])
        if len(old_episodes)!=len(new_episodes):raise ValueError('Episode coverage changed')
        for before,after in zip(old_episodes,new_episodes):
            old_first,new_first=before.get('first_input'),after.get('first_input')
            if old_first is not None and new_first is None:reasons.append('Previously observed response missing')
            elif old_first is not None and new_first is not None and new_first-old_first>.15:
                reasons.append('First directional response over 150 ms later; repeat to assess scheduling variation')
        def outside_seconds(value):
            return sum(high-low for low,high in value.get('unexpected_directional_intervals',[]))
        if outside_seconds(row)>outside_seconds(prior)+.1:
            reasons.append('More directional movement outside allowed windows')
        if len(row.get('unexpected_inputs',[]))>len(prior.get('unexpected_inputs',[])):
            reasons.append('More unexpected movement starts')
        if row.get('guard_failures',0)>prior.get('guard_failures',0):reasons.append('More guard failures')
        if reasons:regressions.append(dict(case=row['case'], trial=row['trial'],reasons=reasons))
    return dict(regressions=regressions, baseline_runtime=baseline['runtime']['sha256'])


def verify_report(report_path, runtime_root=ROOT):
    report = json.loads(Path(report_path).read_text(encoding='utf8'))
    manifest = load_manifest()
    expected = {(c['id'], n) for c in manifest['cases'] for n in range(1, manifest['release_repeats'] + 1)}
    actual = [(r['case'], r['trial']) for r in report.get('trials', [])]
    if not report.get('passed') or not report.get('release_eligible'):
        raise ValueError('Replay report is failed or only a diagnostic subset')
    comparison=report.get('comparison',{})
    if comparison.get('regressions') != [] or not comparison.get('baseline_runtime') or not comparison.get('baseline_report_sha256'):
        raise ValueError('A release requires a recorded comparison with the previous runtime')
    if set(actual) != expected or len(actual) != len(expected) or not all(r['passed'] for r in report['trials']):
        raise ValueError('Required cases/repeats are missing, duplicated, or failed')
    if report.get('manifest_sha256') != digest(MANIFEST) or report.get('profile') != manifest['profile']:
        raise ValueError('Replay report annotations or profile changed')
    if report.get('runtime') != runtime_fingerprint(runtime_root) or report.get('harness') != harness_fingerprint():
        raise ValueError('Source or checks changed after the replay report')
    if report.get('dependencies') != dependencies():
        raise ValueError('Python or dependencies changed after the replay report')
    return report


def run_gate(video_dir, output, runtime_root=ROOT, cases=None, repeats=None, baseline=None):
    manifest = load_manifest()
    repeats = manifest['release_repeats'] if repeats is None else repeats
    if repeats < 1:
        raise ValueError('Repeats must be positive')
    chosen = set(cases) if cases is not None else {c['id'] for c in manifest['cases']}
    all_ids = {c['id'] for c in manifest['cases']}
    if not chosen or chosen - all_ids:
        raise ValueError('Unknown or empty case selection')
    selected = [c for c in manifest['cases'] if c['id'] in chosen]
    output.mkdir(parents=True, exist_ok=True)
    checked_files = {}
    for case in selected:
        path = video_dir / case['file']
        if case['file'] not in checked_files:
            checked_files[case['file']] = digest(path)
        if checked_files[case['file']] != case['sha256']:
            raise ValueError(f'Recording content changed: {case["file"]}')
    report = dict(schema=1, passed=False, release_eligible=False,
                  runtime=runtime_fingerprint(runtime_root), harness=harness_fingerprint(),
                  manifest_sha256=digest(MANIFEST), recordings=checked_files,
                  profile=manifest['profile'], repeats=repeats, trials=[],
                  dependencies=dependencies(),
                  scope='Recorded pixels to simulated directional dispatch; no Android movement, follower clearance, or full dungeon proof.')
    report_path = output / 'summary.json'
    def save(): report_path.write_text(json.dumps(report, indent=2), encoding='utf8')
    save()
    for case in selected:
        for trial in range(1, repeats + 1):
            destination = output / case['id'] / str(trial)
            destination.mkdir(parents=True, exist_ok=True)
            request = dict(case=case, profile=manifest['profile'], video=str(video_dir / case['file']))
            request_path = destination / 'request.json'
            request_path.write_text(json.dumps(request), encoding='utf8')
            print(f'Replay {case["id"]} {trial}/{repeats} (offline)', flush=True)
            started = time.monotonic()
            with (destination / 'process.log').open('w', encoding='utf8') as log:
                process = subprocess.run([sys.executable, str(ROOT / 'reliability_gate.py'), '_replay',
                    '--runtime-root', str(runtime_root), '--request', str(request_path), '--output', str(destination)],
                    stdout=log, stderr=log, timeout=case['end'] - case['start'] + 300)
            if process.returncode:
                row = dict(passed=False, errors={'process': f'exit {process.returncode}; see process.log'})
            else:
                result = json.loads((destination / 'result.json').read_text(encoding='utf8'))
                row = check_trial(result, case)
            row.update(case=case['id'], trial=trial, elapsed=round(time.monotonic() - started, 2))
            report['trials'].append(row)
            print(json.dumps(row), flush=True)
            save()
    unchanged = report['runtime'] == runtime_fingerprint(runtime_root) and report['harness'] == harness_fingerprint()
    report['source_unchanged'] = unchanged
    report['passed'] = unchanged and all(r['passed'] for r in report['trials'])
    report['release_eligible'] = chosen == all_ids and repeats == manifest['release_repeats'] and baseline is not None
    if baseline:
        report['comparison'] = compare(report, json.loads(Path(baseline).read_text(encoding='utf8')))
        report['comparison']['baseline_report_sha256'] = digest(baseline)
        report['passed'] = report['passed'] and not report['comparison']['regressions']
    save()
    return report


def replay_request(args):
    # Load only the selected source tree's runtime; use this same test harness
    # for both versions. No installed app, ADB instance, or settings are used.
    sys.path.insert(0, str(args.runtime_root.resolve()))
    runtime_fingerprint(args.runtime_root)
    import legion
    if Path(legion.__file__).resolve().parent != args.runtime_root.resolve()/'legion':
        raise ValueError('Selected runtime was not imported from the requested source tree')
    import cv2
    import numpy as np
    import importlib.util
    spec = importlib.util.spec_from_file_location('replay_reactions', ROOT / 'replay_reactions.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    cv2.setNumThreads(2)
    request = json.loads(args.request.read_text(encoding='utf8'))
    case, profile = request['case'], request['profile']
    module.replay(Path(request['video']), case['crop'], case['start'], case['end'], args.output,
           False, np.array(case['transform'], np.float32) if case.get('transform') else None,
           catalog_id=case.get('catalog_id', 'S_f1002'), **profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run')
    run.add_argument('video_dir', type=Path); run.add_argument('--output', required=True, type=Path)
    run.add_argument('--runtime-root', type=Path, default=ROOT)
    run.add_argument('--cases', nargs='+'); run.add_argument('--repeats', type=int)
    run.add_argument('--baseline', type=Path)
    verify = sub.add_parser('verify'); verify.add_argument('report', type=Path)
    worker = sub.add_parser('_replay')
    worker.add_argument('--runtime-root', type=Path, required=True)
    worker.add_argument('--request', type=Path, required=True); worker.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == '_replay': replay_request(args); return 0
        if args.command == 'verify': verify_report(args.report); print('Release replay gate passed.'); return 0
        report = run_gate(args.video_dir.resolve(), args.output.resolve(), args.runtime_root.resolve(), args.cases, args.repeats, args.baseline)
        return 0 if report['passed'] else 1
    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
        print(f'Reliability gate failed: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
