"""Recorded-video readiness gate. No emulator connection or live inputs.

Onsets are conservative manual intervals from full-resolution frame inspection,
not the detector's own timestamps. Original footage has effects and DG Goal open.
"""
import argparse
import contextlib
import io
import json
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


def evaluate(result,episodes,limit=.5):
    actions=result.get('inputs',result.get('taps',[]))
    returns=sorted(result['clip_start']+tap['seconds'] for tap in actions if tap.get('purpose')=='fight')
    taps=sorted(result['clip_start']+tap['seconds'] for tap in actions if tap.get('purpose')!='fight')
    beyond_video=[t for t in taps if t>result.get('clip_end',float('inf'))]
    taps=[t for t in taps if t<=result.get('clip_end',float('inf'))]
    outside=[t for t in taps if not any(row['onset'][0]<=t<=row['end'] for row in episodes)]
    follow=[t for t in outside if any(row['end']<t<=row['end']+row.get('follow_through',0) and
            any(row['onset'][0]<=earlier<=row['end'] for earlier in taps) for row in episodes)]
    unexpected=[t for t in outside if t not in follow]
    rows=[]
    for episode in episodes:
        low,high=episode['onset']
        first=next((t for t in taps if low<=t<=episode['end']),None)
        delay=[round(max(0,first-high),3),round(first-low,3)] if first is not None else None
        rows.append(dict(onset_interval=episode['onset'],first_input=round(first,3) if first is not None else None,
                         delay_interval=delay,passed=first is not None and first-low<=limit+1e-9))
    errors={name:result[name].get('error') for name in ('scanner','map_tracker') if result[name].get('error')}
    return dict(passed=all(row['passed'] for row in rows) and not unexpected and not errors,
                episodes=rows,unexpected_inputs=unexpected,errors=errors,
                unscorable_after_video=beyond_video,
                return_to_fight_inputs=returns,
                follow_through_inputs=follow,
                scanner_fps=result['scanner']['checks_per_second'],guard_failures=len(result['guard_failures']))


def benchmark(video_dir,output,repeats=3,cases=None):
    trials=[];output.mkdir(parents=True,exist_ok=True)
    for name,case in CASES.items():
        if cases is not None and name not in cases:continue
        for repeat in range(1,repeats+1):
            print(f'Replay {name} {repeat}/{repeats} (offline)',flush=True)
            destination=output/f'{name.lower()}-{repeat}'
            with contextlib.redirect_stdout(io.StringIO()):
                transform=np.array(case['transform']) if 'transform' in case else None
                result=replay(video_dir/case['file'],case['crop'],case['start'],case['end'],destination,False,transform,
                              case.get('catalog_id','S_f1002'),max_fps=case.get('max_fps',30))
            row=dict(boss=name,trial=repeat,**evaluate(result,case['episodes']))
            trials.append(row);print(json.dumps(row),flush=True)
    report=dict(passed=all(row['passed'] for row in trials),target_seconds=.5,trials=trials,
                scope='First-visible warning to simulated input dispatch. Does not measure Android latency, movement or damage avoidance.',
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
