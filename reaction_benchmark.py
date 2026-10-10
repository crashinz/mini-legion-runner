"""Recorded-video readiness gate. No emulator connection or live inputs.

Onsets are conservative manual intervals from full-resolution frame inspection,
not the detector's own timestamps. Original footage has effects and DG Goal open.
"""
import argparse
import contextlib
import io
import json
import math
from pathlib import Path
import numpy as np

from replay_reactions import replay

CASES={
    'Sareal':dict(file='Screen Recording 2026-10-04 220746.mp4',crop=[0,38,780,1425],start=0,end=4.6,
                  episodes=[dict(onset=[.567,.600],end=4.6)]),
    'Eldrin':dict(file='Screen Recording 2026-10-04 221011.mp4',crop=[0,38,780,1425],start=0,end=9.7,
                  episodes=[dict(onset=[5.900,6.000],end=9.7)]),
    'Algar':dict(file='Screen Recording 2026-10-04 215405.mp4',crop=[0,34,784,1428],start=24,end=63,
                 episodes=[dict(onset=[30.833,30.900],end=37),dict(onset=[55.867,55.933],end=62)]),
}

# Fixed viewport registration measured against the live diagnostic frame,
# not fitted to warning locations. This recording includes a small border.
OCT6_TRANSFORM=[[.993656758,-.000028628921,-2.95469236],[-.00000331618212,.994253850,1.00558737]]
CASES.update({
    'Kaelthar effects Oct7':dict(file='Screen Recording 2026-10-07 204820.mp4',crop=[0,0,782,1390],start=77,end=94,
                      catalog_id='S_f1001',max_fps=30,
                      transform=[[780/782,0,0],[0,1387/1390,0]],episodes=[]),
    'Zarcal Oct7':dict(file='Screen Recording 2026-10-07 204820.mp4',crop=[0,0,782,1390],start=124,end=137,
                      catalog_id='S_f1001',max_fps=30,
                      transform=[[780/782,0,0],[0,1387/1390,0]],
                      episodes=[dict(onset=[131.7,131.8],end=135,follow_through=1.3)]),
    'Saris Oct7':dict(file='Screen Recording 2026-10-07 204820.mp4',crop=[0,0,782,1390],start=199,end=208,
                      catalog_id='S_f1001',max_fps=30,
                      transform=[[780/782,0,0],[0,1387/1390,0]],
                      episodes=[dict(onset=[202.6,202.7],end=205.5,follow_through=1.3)]),
    'Ragmar Oct7':dict(file='Screen Recording 2026-10-07 204820.mp4',crop=[0,0,782,1390],start=263,end=305,
                      catalog_id='S_f1001',max_fps=30,
                      transform=[[780/782,0,0],[0,1387/1390,0]],
                      episodes=[dict(onset=[274.3,274.4],end=277,follow_through=1.3),
                                dict(onset=[299.7,299.8],end=303,follow_through=1.3)]),
    'Ed Van Oct7':dict(file='Screen Recording 2026-10-07 003106.mp4',crop=[0,0,784,1392],start=0,end=69,
                      catalog_id='S_f1003',max_fps=30,
                      transform=[[780/784,0,0],[0,1387/1392,0]],
                      # Follow-through is scored separately; it cannot satisfy
                      # the first-input gate or excuse a missing warning.
                      episodes=[dict(onset=[20.7,20.8],end=24,follow_through=1.3),
                                dict(onset=[46.367,46.433],end=53,follow_through=1.3)]),
    'Harrfka Dim Mine':dict(file='Screen Recording 2026-10-06 205159.mp4',crop=[0,0,784,1392],start=388,end=399,
                          catalog_id='S_f1003',transform=[[780/784,0,0],[0,1387/1392,0]],
                          episodes=[dict(onset=[391.933,392.0],end=399)]),
    'Vexis Oct6':dict(file='Screen Recording 2026-10-06 203243.mp4',crop=[0,0,788,1390],start=224,end=234,
                     # Full-resolution frame review: floor below the bear is
                     # clear at 227.833; the first red warning rim is visible
                     # at 227.900. The earlier 227.7 bound was a coarse estimate
                     # during ordinary party effects, not a visible warning.
                     transform=OCT6_TRANSFORM,episodes=[dict(onset=[227.833,227.9],end=234)]),
    'Algar Oct6':dict(file='Screen Recording 2026-10-06 203243.mp4',crop=[0,0,788,1390],start=310,end=323,
                     transform=OCT6_TRANSFORM,episodes=[dict(onset=[316.8,316.9],end=323)]),
})


def movement_evidence(actions,clip_start,clip_end):
    """Dispatch points and directional spans; DOWN, UP and centred waits are not movement."""
    points=[];spans=[];beyond=[];errors=[]
    origin=None;began=None;purpose=None
    def finish(at):
        nonlocal began
        if began is not None:
            if at>began:spans.append((began,at,purpose))
            began=None
    for row in actions:
        at=clip_start+row['seconds'];kind=row.get('kind','tap')
        if not math.isfinite(at):
            errors.append('Input timestamp is not finite');continue
        current=row.get('purpose',purpose if kind=='joystick_contact' else None)
        if kind=='joystick_contact':
            action=row['action']
            if action==0:
                if origin is not None:errors.append('New joystick DOWN before release')
                finish(at);origin=(row['x'],row['y']);purpose=None
                continue
            if action==1:
                finish(at);origin=None;purpose=None
                continue
            if action!=2 or origin is None:
                errors.append('Joystick MOVE without a valid contact');continue
            moving=math.hypot(row['x']-origin[0],row['y']-origin[1])>=20
            if not moving:
                finish(at);purpose=None;continue
            if at>clip_end:beyond.append(at)
            if began is not None and current!=purpose:finish(at)
            if began is None:began=at
            purpose=current
        elif kind in ('joystick','swipe'):
            duration=row['duration']/1000
            if not math.isfinite(duration) or duration<0:errors.append('Invalid swipe duration');continue
            if duration and math.hypot(row['x2']-row['x1'],row['y2']-row['y1'])>=20:
                spans.append((at,at+duration,current))
                if at>clip_end:beyond.append(at)
                elif at+duration>clip_end:beyond.append(at+duration)
        elif kind=='tap':
            points.append((at,current))
            if at>clip_end:beyond.append(at)
        else:errors.append(f'Unknown input kind: {kind}')
    if origin is not None:
        errors.append('Joystick contact was never released')
        finish(clip_end if math.isfinite(clip_end) else began or clip_start)
    return points,spans,beyond,errors


def uncovered_intervals(start,end,allowed):
    """Return every part of a directional span outside the union of allowed windows."""
    gaps=[];cursor=start
    for low,high in sorted(allowed):
        if high<=cursor:continue
        if low>=end:break
        if low>cursor:gaps.append((cursor,min(low,end)))
        cursor=max(cursor,high)
        if cursor>=end:break
    if cursor<end:gaps.append((cursor,end))
    return gaps


def evaluate(result,episodes,limit=.5):
    """Score behavior within the supplied footage, with post-clip activity unscorable.

    Later commands cannot satisfy a missing reaction or establish a new observed
    regression. Contact closure is still required, and the portion of every
    directional interval inside the clip must stay within allowed windows.
    """
    if not math.isfinite(limit) or limit<0:raise ValueError('Reaction limit must be finite and nonnegative')
    for episode in episodes:
        low,high=episode['onset'];end=episode['end'];follow=episode.get('follow_through',0)
        if not all(math.isfinite(x) for x in (low,high,end,follow)) or not low<=high<=end or follow<0:
            raise ValueError('Invalid warning episode interval')
    start=result['clip_start'];end=result.get('clip_end',float('inf'))
    if not math.isfinite(start) or math.isnan(end) or end<=start:raise ValueError('Invalid replay clip interval')
    actions=result.get('inputs',result.get('taps',[]))
    points,spans,beyond_video,input_errors=movement_evidence(actions,start,end)
    starts=points+[(low,purpose) for low,high,purpose in spans]
    returns=sorted(at for at,purpose in starts if purpose=='fight')
    taps=sorted(at for at,purpose in starts if purpose!='fight' and at<=end)
    outside=[t for t in taps if not any(row['onset'][0]<=t<=row['end'] for row in episodes)]
    follow=[t for t in outside if any(row['end']<t<=row['end']+row.get('follow_through',0) and
            any(row['onset'][0]<=earlier<=row['end'] for earlier in taps) for row in episodes)]
    unexpected=[t for t in outside if t not in follow]
    allowed=[(row['onset'][0],row['end']+(row.get('follow_through',0) if
              any(row['onset'][0]<=at<=row['end'] for at in taps) else 0)) for row in episodes]
    directional=[(low,min(high,end)) for low,high,purpose in spans if purpose!='fight' and low<=end]
    unexpected_spans=[gap for low,high in directional for gap in uncovered_intervals(low,high,allowed)]
    rows=[]
    for episode in episodes:
        low,high=episode['onset']
        first=next((t for t in taps if low<=t<=episode['end']),None)
        delay=[round(max(0,first-high),3),round(first-low,3)] if first is not None else None
        rows.append(dict(onset_interval=episode['onset'],first_input=round(first,3) if first is not None else None,
                         delay_interval=delay,passed=first is not None and first-low<=limit+1e-9))
    errors={name:result.get(name,{}).get('error') for name in ('scanner','map_tracker') if result.get(name,{}).get('error')}
    if input_errors:errors['inputs']=input_errors
    scanner=result.get('scanner',{})
    if scanner.get('frames',scanner.get('checks_per_second',0))<=0:errors['scanner_evidence']='No scanner frames checked'
    if 'checks' in result and not result['checks']:errors['replay_evidence']='No replay observations'
    # Old tap-only evaluation records remain supported. Full replay results must
    # prove that their recording feed reached the requested end, including quiet clips.
    if 'recording_feed' in result:
        feed=result['recording_feed']
        if feed.get('error'):errors['recording_feed']=feed['error']
        if feed.get('published',0)<=0 or feed.get('completed') is not True or feed.get('source_coverage_complete') is not True:
            errors['recording_coverage']='Recording feed did not prove complete clip coverage'
    if result.get('completed') is False:errors['replay_evidence']='Replay stopped before completion'
    guards=result.get('guard_failures',[])
    return dict(passed=all(row['passed'] for row in rows) and not unexpected and not unexpected_spans and
                not errors and not guards,
                episodes=rows,unexpected_inputs=unexpected,errors=errors,
                directional_intervals=directional,unexpected_directional_intervals=unexpected_spans,
                unscorable_after_video=sorted(beyond_video),
                scope='Only behavior within the supplied footage is scored; post-clip activity cannot prove success or regression.',
                limitations=['Commands or movement after clip_end were not scored.'] if beyond_video else [],
                return_to_fight_inputs=returns,
                follow_through_inputs=follow,
                scanner_fps=scanner.get('checks_per_second',0),guard_failures=len(guards))


def benchmark(video_dir,output,repeats=3,cases=None):
    if isinstance(repeats,bool) or not isinstance(repeats,int) or repeats<1:
        raise ValueError('Repeats must be a positive integer')
    selected=list(CASES) if cases is None else list(cases)
    if not selected:raise ValueError('Select at least one replay case')
    unknown=[name for name in selected if name not in CASES]
    if unknown:raise ValueError(f'Unknown replay cases: {unknown}')
    if len(set(selected))!=len(selected):raise ValueError('Replay cases must not be duplicated')
    trials=[];output.mkdir(parents=True,exist_ok=True)
    for name,case in CASES.items():
        if name not in selected:continue
        for repeat in range(1,repeats+1):
            print(f'Replay {name} {repeat}/{repeats} (offline)',flush=True)
            destination=output/f'{name.lower()}-{repeat}'
            with contextlib.redirect_stdout(io.StringIO()):
                transform=np.array(case['transform']) if 'transform' in case else None
                result=replay(video_dir/case['file'],case['crop'],case['start'],case['end'],destination,False,transform,
                              case.get('catalog_id','S_f1002'),max_fps=case.get('max_fps',30))
            row=dict(boss=name,trial=repeat,**evaluate(result,case['episodes']))
            trials.append(row);print(json.dumps(row),flush=True)
    report=dict(passed=bool(trials) and all(row['passed'] for row in trials),target_seconds=.5,trials=trials,
                scope='First-visible warning to simulated input dispatch within supplied footage; post-clip activity is unscorable. Does not measure Android latency, movement or damage avoidance.',
                annotations='Conservative manual onset intervals. Occlusion can conceal earlier warning pixels. No detector-derived onset labels.')
    (output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('video_dir',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--cases',nargs='+',choices=list(CASES),help='Run selected recordings without emulator inputs.')
    args=parser.parse_args()
    if args.repeats<1:parser.error('--repeats must be positive')
    report=benchmark(args.video_dir,args.output,args.repeats,args.cases)
    raise SystemExit(0 if report['passed'] else 1)
