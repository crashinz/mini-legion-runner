"""Developer-only, real-time recorded-video replay. Cannot connect to ADB.

Uses the production scanner, screen selection, dungeon guard, movement planner,
freshness checks and tap dispatch, replacing only the device with a tap recorder.
Recordings cannot respond to movement or panel clicks, so this exercises combat
movement with the recorded panel visibility, not dungeon/restart navigation.
"""
import argparse
import json
import threading
import time
from pathlib import Path
import av
import cv2
import numpy as np
from PIL import Image

from legion.config import defaults,assets,apply_catalog_roster
from legion.engine import Runner,Control,Stopped,RunError
from legion.positions import PositionController
from legion.warning_scan import FastWarningScanner,MapTracker
from legion.vision import normalized


class ReplayCapture:
    def __init__(self,path,crop,start,end,transform=None,max_fps=30):
        self.path,self.crop,self.begin,self.end=path,crop,start,end
        self.transform=transform
        if not 1<=max_fps<=60:raise ValueError('Replay frame rate must be 1 to 60.')
        self.frame_interval=.95/max_fps
        self.lock=threading.Lock();self.stopped=threading.Event();self.done=threading.Event()
        self.ready=threading.Event();self.frame=None;self.started=None;self.error=None
        self.skipped_late=0;self.delivery_ages=[]
        self.thread=threading.Thread(target=self.play,daemon=True)

    def play(self):
        try:
            with av.open(str(self.path)) as container:
                # Match the live decoder's bounded worker count. Automatic
                # decoder threading competes with the recognition workers.
                container.streams.video[0].codec_context.thread_count=1
                if self.begin:container.seek(int(self.begin*av.time_base))
                last=-float('inf')
                for frame in container.decode(video=0):
                    if self.stopped.is_set():break
                    t=float(frame.time)
                    if t<self.begin:continue
                    if t>self.end:break
                    if t-last<self.frame_interval:continue
                    last=t
                    # Decode through overdue pictures without spending another
                    # RGB conversion on each one. Keep the original source
                    # timestamp; never relabel a delayed picture as current.
                    if self.started is not None and time.monotonic()-(self.started+t-self.begin)>self.frame_interval:
                        self.skipped_late+=1
                        continue
                    raw=frame.to_image().crop(self.crop).convert('RGB')
                    image=(Image.fromarray(cv2.warpAffine(np.asarray(raw),self.transform,(780,1387)))
                           if self.transform is not None else normalized(raw))
                    if self.started is None:self.started=time.monotonic()
                    target=self.started+t-self.begin
                    if self.stopped.wait(max(0,target-time.monotonic())):break
                    with self.lock:
                        self.frame=(image,target)
                    self.delivery_ages.append(time.monotonic()-target)
                    self.ready.set()
        except Exception as exc:self.error=str(exc)
        finally:self.done.set();self.ready.set()

    def latest(self,after=0.,max_age=.4):
        with self.lock:frame=self.frame
        if frame is None or frame[1]<=after or time.monotonic()-frame[1]>max_age:return None
        return frame

    def close(self):self.stopped.set();self.thread.join(timeout=2)

    def stats(self):
        return dict(skipped_late=self.skipped_late,published=len(self.delivery_ages),
                    max_delivery_age=max(self.delivery_ages,default=0),
                    p95_delivery_age=float(np.percentile(self.delivery_ages,95)) if self.delivery_ages else None)


class RecordedDevice:
    def __init__(self,capture):self.capture=capture;self.taps=[];self.swipes=[];self.inputs=[]
    def screenshot(self):
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            frame=self.capture.latest()
            if frame is not None:return frame[0]
            if self.capture.done.is_set():raise Stopped()
            time.sleep(.01)
        raise RuntimeError('Recording feed starved; replay incomplete')
    screenshot_raw=screenshot
    def tap(self,x,y):
        row=dict(seconds=time.monotonic()-self.capture.started,x=x,y=y,kind='tap')
        self.taps.append(row);self.inputs.append(row)
    def swipe(self,x1,y1,x2,y2,duration):
        row=dict(seconds=time.monotonic()-self.capture.started,x1=x1,y1=y1,x2=x2,y2=y2,duration=duration,kind='joystick')
        self.swipes.append(row);self.inputs.append(row)
        time.sleep(duration/1000)  # Model the bounded input command, never send it.


def replay(path,crop,start,end,output,save_frames=True,transform=None,catalog_id='S_f1002',max_fps=30,direct_hold=False,combat_loop=False,boss_index=0):
    cfg=defaults();cfg.update(json.loads((assets()/'snakebog.json').read_text(encoding='utf8')))
    catalog=json.loads((assets()/'dungeons.json').read_text(encoding='utf8'))['dungeons']
    apply_catalog_roster(cfg,next(row for row in catalog if row['id']==catalog_id))
    cfg.update(avoidance_mode='Dodge',catalog_id=catalog_id,screen_ratio=1387/780)
    capture=ReplayCapture(path,crop,start,end,transform,max_fps);device=RecordedDevice(capture);logs=[];checks=[];frames=[]
    runner=Runner(device,cfg,Control(),lambda kind,value:logs.append(str(value)) if kind=='log' else None)
    if direct_hold:
        from legion.held_joystick import HeldJoystick
        def contact(action,x,y):
            device.inputs.append(dict(seconds=time.monotonic()-capture.started,x=x,y=y,
                                      action=action,kind='joystick_contact'))
        capture.joystick_touch=contact
        runner.held_joystick=HeldJoystick(capture,runner.control)
    runner.positioning=PositionController(cfg['panel'],runner.avoidance.navigator)
    runner.positioning.gather_enabled=True
    def record(image,plan,processing,sent):
        for action in device.inputs[-sent:] if sent else ():
            action['purpose']=plan.purpose
        checks.append(dict(seconds=runner.capture_started-capture.started,state=plan.state,
            reason=plan.reason,destination=plan.destination,inputs=sent,input_kind=runner.last_input_kind,
            taps=sent if runner.last_input_kind=='tap' else 0,drags=sent if runner.last_input_kind=='joystick' else 0,processing=processing,
            first_input_seconds=runner.first_warning_input_at-capture.started if sent else None,
            warning_seconds=runner.warning_observed_at-capture.started if runner.warning_observed_at is not None else None,
            frame_age=time.monotonic()-runner.capture_started,detection=dict(runner.avoidance.diagnostic)))
        changed=len(checks)==1 or checks[-2]['state']!=plan.state
        frames.append(image if save_frames and (sent or changed) else None)
    runner.record_warning=record
    capture.thread.start();capture.ready.wait(5)
    if capture.error:raise RuntimeError(capture.error)
    if combat_loop:
        # Ordered runs learn these face patches before pressing Go. Reproduce
        # that setup from the visible recorded list, not a catalog portrait.
        snapshot=capture.latest()[0]
        rows=runner.status_rows(snapshot)
        if len(rows)<=boss_index:raise RuntimeError('Replay needs the selected boss row visible in its first frame.')
        from legion.vision import pixel_box
        left,*_=pixel_box(cfg['panel'],snapshot)
        runner.portraits=[];cfg['roster']=[]
        for _,_,center in rows:
            runner.portraits.append(snapshot.crop((left+30,round(center-20),left+55,round(center-1))))
            cfg['roster'].append(dict(name='Recorded boss',status_dy=10.5))
    runner.live_capture=capture;runner.in_combat=True
    runner.warning_scanner=FastWarningScanner(capture,cfg['panel'])
    runner.map_tracker=MapTracker(capture,runner.avoidance.navigator,runner.warning_scanner,cfg['panel'])
    guards=[]
    if combat_loop:
        original_check=runner.control.check
        def check():
            original_check()
            if capture.done.is_set():raise Stopped()
        runner.control.check=check
    try:
        if combat_loop:
            runner.wait_with_avoidance(boss_index)
        while not combat_loop and not capture.done.is_set():
            image=runner.screen()
            try:runner.observe_warning(image)
            except RunError as exc:guards.append(dict(seconds=runner.capture_started-capture.started,reason=str(exc)))
            runner.wait_combat_frame()
    except Stopped:pass
    except RunError as exc:guards.append(dict(seconds=runner.capture_started-capture.started,reason=str(exc)))
    finally:
        if getattr(runner,'held_joystick',None):runner.held_joystick.close()
        runner.map_tracker.close();runner.warning_scanner.close();capture.close()
        # The recorder closure captures runner; retaining it on runner creates
        # a cycle holding the map and frame buffers after every replay. Break
        # that cycle before the next timed trial rather than waiting for GC.
        runner.record_warning=None
    if capture.error:raise RuntimeError(capture.error)
    output.mkdir(parents=True,exist_ok=True)
    for i,(row,image) in enumerate(zip(checks,frames)):
        if image is not None:
            row['image']=f'frame-{i:03}.png';image.save(output/row['image'])
    result=dict(source=path.name,clip_start=start,clip_end=end,feed_max_fps=max_fps,checks=checks,taps=device.taps,swipes=device.swipes,inputs=device.inputs,
        recording_feed=capture.stats(),
        scanner=runner.warning_scanner.stats(),map_tracker=runner.map_tracker.stats(),logs=logs+runner.warning_scanner.events(),guard_failures=guards,
        limits='Simulated dispatch only. No ADB, movement response, panel toggles, or damage-avoidance proof.')
    (output/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('checks','logs')},indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('--crop',nargs=4,type=int,default=[0,38,780,1425])
    p.add_argument('--start',type=float,default=0);p.add_argument('--end',type=float,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--no-frames',action='store_true',help='Keep timing records only; never changes replay processing.')
    p.add_argument('--catalog-id',default='S_f1002')
    p.add_argument('--max-fps',type=int,default=30,help='Feed rate cap; 30 matches the live scrcpy setting.')
    args=p.parse_args();replay(args.video,args.crop,args.start,args.end,args.output,not args.no_frames,catalog_id=args.catalog_id,max_fps=args.max_fps)
