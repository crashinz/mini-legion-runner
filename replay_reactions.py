"""Developer-only, real-time recorded-video replay. Cannot connect to ADB.

Uses the production scanner, screen selection, dungeon guard, movement planner,
freshness checks and tap dispatch, replacing only the device with a tap recorder.
Recordings cannot respond to movement or panel clicks, so this exercises combat
movement with the recorded panel visibility, not dungeon/restart navigation.
"""
import argparse
import json
import threading
import tempfile
import zlib
import queue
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
from legion.vision import normalized,prepare_video_frame
try:
    from legion.capture import PublishedFrames
except ImportError:
    # The same harness also measures frozen historical runtimes. Their
    # scanners do not consume precursor history; report its absence explicitly.
    PublishedFrames=None


class ReplayCapture:
    def __init__(self,path,crop,start,end,transform=None,max_fps=30,source_delay=0.,native_size=None):
        self.path,self.crop,self.begin,self.end=path,crop,start,end
        self.transform=transform
        if not 0<=source_delay<=1:raise ValueError('Source delay must be between zero and one second.')
        self.source_delay=source_delay
        self.native_size=native_size
        if not 1<=max_fps<=60:raise ValueError('Replay frame rate must be 1 to 60.')
        self.frame_interval=.95/max_fps
        self.lock=threading.Lock();self.stopped=threading.Event();self.done=threading.Event()
        self.ready=threading.Event();self.frame=None;self.started=None;self.error=None
        self.published_frames=PublishedFrames() if PublishedFrames is not None else None
        self.skipped_late=0;self.delivery_ages=[]
        self.first_source_time=None;self.last_source_time=None;self.completed=False
        self.prefetch_seconds=[];self.prefetch_underruns=0
        self.thread=threading.Thread(target=self.play,daemon=True)

    def prepare(self):
        """Render native replay pixels before the timed test, using a disk spool.

        Video export scaling is not part of the live capture pipeline. Keeping
        it off the timed producer avoids silently adding latency to the test.
        Source times remain unchanged; only playback delivery is scheduled.
        """
        self.spool=tempfile.TemporaryFile();self.prepared=[]
        with av.open(str(self.path)) as container:
            container.streams.video[0].codec_context.thread_count=1
            if self.begin:container.seek(int(self.begin*av.time_base))
            last=-float('inf')
            for frame in container.decode(video=0):
                t=float(frame.time)
                if t<self.begin:continue
                if t>self.end:break
                if t-last<self.frame_interval:continue
                last=t
                raw=frame.to_image().crop(self.crop).convert('RGB')
                image=(Image.fromarray(cv2.warpAffine(np.asarray(raw),self.transform,(780,1387)))
                       if self.transform is not None else normalized(raw))
                if self.native_size:image=image.resize(self.native_size,Image.Resampling.LANCZOS)
                prepared=normalized(image)
                offset=self.spool.tell()
                pixels=image.tobytes()+prepared.tobytes()
                packed=pixels if getattr(self,'raw_spool',False) else zlib.compress(pixels,1)
                self.spool.write(packed)
                self.prepared.append((t,offset,len(packed),image.size,prepared.size))
        self.spool.flush()

    def _prefetch_prepared(self):
        """Keep bounded disk/decompression work off the delivery deadline."""
        try:
            for index,(t,offset,length,size,normal_size) in enumerate(self.prepared):
                if self.stopped.is_set():break
                read_started=time.perf_counter()
                self.spool.seek(offset)
                packed=self.spool.read(length)
                pixels=packed if getattr(self,'raw_spool',False) else zlib.decompress(packed)
                split=size[0]*size[1]*3
                image=Image.frombytes('RGB',size,pixels[:split])
                image._legion_normalized_frame=Image.frombytes('RGB',normal_size,pixels[split:])
                self.prefetch_seconds.append(time.perf_counter()-read_started)
                while not self.stopped.is_set():
                    try:self.prefetched.put((t,image),timeout=.05);break
                    except queue.Full:pass
                if index>=2:self.prefetch_ready.set()
        except Exception as exc:self.error=str(exc)
        finally:self.prefetch_done.set();self.prefetch_ready.set()

    def play(self):
        if hasattr(self,'spool'):
            try:
                self.prefetched=queue.Queue(maxsize=3)
                self.prefetch_ready=threading.Event();self.prefetch_done=threading.Event()
                self.prefetch_thread=threading.Thread(target=self._prefetch_prepared,daemon=True)
                self.prefetch_thread.start()
                while not self.prefetch_ready.wait(.05):
                    if self.stopped.is_set():return
                self.started=time.monotonic()
                while not self.stopped.is_set():
                    try:t,image=self.prefetched.get(timeout=.05)
                    except queue.Empty:
                        if self.prefetch_done.is_set():break
                        self.prefetch_underruns+=1
                        continue
                    target=self.started+t-self.begin
                    if time.monotonic()-(target+self.source_delay)>self.frame_interval:
                        self.skipped_late+=1;continue
                    if self.stopped.wait(max(0,target+self.source_delay-time.monotonic())):break
                    with self.lock:
                        self.frame=(image,target)
                        if self.published_frames is not None:self.published_frames.add(image,target)
                    self.delivery_ages.append(time.monotonic()-target);self.ready.set()
                    if self.first_source_time is None:self.first_source_time=t
                    self.last_source_time=t
                self.completed=not self.stopped.is_set() and self.error is None
            except Exception as exc:self.error=str(exc)
            finally:self.done.set();self.ready.set()
            return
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
                    if self.started is not None and time.monotonic()-(self.started+t-self.begin+self.source_delay)>self.frame_interval:
                        self.skipped_late+=1
                        continue
                    raw=frame.to_image().crop(self.crop).convert('RGB')
                    image=(Image.fromarray(cv2.warpAffine(np.asarray(raw),self.transform,(780,1387)))
                           if self.transform is not None else normalized(raw))
                    if self.native_size:image=image.resize(self.native_size,Image.Resampling.LANCZOS)
                    prepare_video_frame(image)
                    if self.started is None:self.started=time.monotonic()
                    target=self.started+t-self.begin
                    if self.stopped.wait(max(0,target+self.source_delay-time.monotonic())):break
                    with self.lock:
                        self.frame=(image,target)
                        if self.published_frames is not None:self.published_frames.add(image,target)
                    self.delivery_ages.append(time.monotonic()-target)
                    if self.first_source_time is None:self.first_source_time=t
                    self.last_source_time=t
                    self.ready.set()
                self.completed=not self.stopped.is_set() and self.error is None
        except Exception as exc:self.error=str(exc)
        finally:self.done.set();self.ready.set()

    def latest(self,after=0.,max_age=.4):
        with self.lock:frame=self.frame
        if frame is None or frame[1]<=after or time.monotonic()-frame[1]>max_age:return None
        return frame

    def precursor(self,native,captured,after):
        with self.lock:
            if self.stopped.is_set() or self.error is not None or self.published_frames is None:return None
            return self.published_frames.select(native,captured,after,time.monotonic())

    def precursor_valid(self,packet):
        with self.lock:
            return (not self.stopped.is_set() and self.error is None and self.published_frames is not None
                    and self.published_frames.valid(packet))

    def close(self):
        self.stopped.set()
        with self.lock:
            if self.published_frames is not None:self.published_frames.reset()
        if self.thread.ident is not None:self.thread.join(timeout=2)
        prefetch=getattr(self,'prefetch_thread',None)
        if prefetch is not None:prefetch.join(timeout=2)
        if hasattr(self,'spool') and not self.thread.is_alive() and not (prefetch and prefetch.is_alive()):self.spool.close()

    def stats(self):
        return dict(skipped_late=self.skipped_late,published=len(self.delivery_ages),
                    completed=self.completed,error=self.error,precursor_history=self.published_frames is not None,
                    first_source_time=self.first_source_time,last_source_time=self.last_source_time,
                    source_coverage_complete=(self.first_source_time is not None and self.last_source_time is not None
                        and self.first_source_time-self.begin<=2*self.frame_interval
                        and self.end-self.last_source_time<=2*self.frame_interval),
                    max_delivery_age=max(self.delivery_ages,default=0),
                    prefetch_underruns=self.prefetch_underruns,
                    p95_prefetch_seconds=float(np.percentile(self.prefetch_seconds,95)) if self.prefetch_seconds else None,
                    p95_delivery_age=float(np.percentile(self.delivery_ages,95)) if self.delivery_ages else None)


class RecordedDevice:
    def __init__(self,capture):
        self.capture=capture;self.taps=[];self.swipes=[];self.inputs=[]
        self.dispatch_metadata={}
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
        row=dict(seconds=time.monotonic()-self.capture.started,x=x,y=y,kind='tap',**self.dispatch_metadata)
        self.taps.append(row);self.inputs.append(row)
    def swipe(self,x1,y1,x2,y2,duration):
        row=dict(seconds=time.monotonic()-self.capture.started,x1=x1,y1=y1,x2=x2,y2=y2,duration=duration,kind='joystick',**self.dispatch_metadata)
        self.swipes.append(row);self.inputs.append(row)
        time.sleep(duration/1000)  # Model the bounded input command, never send it.


def attribute_movement_dispatches(runner,device):
    """Snapshot accepted tap/swipe purpose before dispatch, only during this observation."""
    observe=runner.observe_warning;points=runner.dodging.points
    missing=object()
    prior_observe=vars(runner).get('observe_warning',missing)
    prior_points=vars(runner.dodging).get('points',missing)
    def planned_points(image,plan,*args,**kwargs):
        result=points(image,plan,*args,**kwargs)
        device.dispatch_metadata={'purpose':plan.purpose} if result else {}
        return result
    def observed(image):
        device.dispatch_metadata={}
        try:return observe(image)
        finally:device.dispatch_metadata={}
    runner.dodging.points=planned_points
    runner.observe_warning=observed
    def restore():
        # Restore instance overrides, or class lookup without a bound-method cycle.
        if prior_points is missing:del runner.dodging.points
        else:runner.dodging.points=prior_points
        if prior_observe is missing:del runner.observe_warning
        else:runner.observe_warning=prior_observe
        device.dispatch_metadata={}
    return restore


def directional_intervals(inputs):
    """Actual off-centre contact only; a centred hold never counts as travel."""
    origin=None;began=None;result=[]
    for row in inputs:
        if row.get('kind')!='joystick_contact':continue
        action=row['action'];at=row['seconds']
        if action==0:
            if began is not None:result.append((began,at))
            origin=np.array([row['x'],row['y']]);began=None
        elif action==2 and origin is not None:
            moving=np.linalg.norm(np.array([row['x'],row['y']])-origin)>=20
            if moving and began is None:began=at
            elif not moving and began is not None:result.append((began,at));began=None
        elif action==1:
            if began is not None:result.append((began,at))
            origin=None;began=None
    return result


def replay(path,crop,start,end,output,save_frames=True,transform=None,catalog_id='S_f1002',max_fps=30,direct_hold=False,combat_loop=False,boss_index=0,source_delay=0.,native_size=None,live_diagnostics=False):
    cfg=defaults();cfg.update(json.loads((assets()/'snakebog.json').read_text(encoding='utf8')))
    catalog=json.loads((assets()/'dungeons.json').read_text(encoding='utf8'))['dungeons']
    apply_catalog_roster(cfg,next(row for row in catalog if row['id']==catalog_id))
    cfg.update(avoidance_mode='Dodge',catalog_id=catalog_id,screen_ratio=1387/780)
    capture=ReplayCapture(path,crop,start,end,transform,max_fps,source_delay,native_size);device=RecordedDevice(capture);logs=[];checks=[];frames=[]
    runner=Runner(device,cfg,Control(),lambda kind,value:logs.append(str(value)) if kind=='log' else None)
    if direct_hold:
        from legion.held_joystick import HeldJoystick
        def contact(action,x,y):
            device.inputs.append(dict(seconds=time.monotonic()-capture.started,x=x,y=y,
                                      action=action,kind='joystick_contact',purpose=runner.held_joystick.purpose))
        capture.joystick_touch=contact
        runner.held_joystick=HeldJoystick(capture,runner.control)
    runner.positioning=PositionController(cfg['panel'],runner.avoidance.navigator)
    runner.positioning.gather_enabled=True
    production_record=runner.record_warning if live_diagnostics else None
    if live_diagnostics:
        from legion.diagnostics import FightDiagnostics
        runner.diagnostics=FightDiagnostics(output/'live-diagnostics',boss_index+1)
    def record(image,plan,processing,sent):
        if live_diagnostics:production_record(image,plan,processing,sent)
        checks.append(dict(seconds=runner.capture_started-capture.started,state=plan.state,
            reason=plan.reason,destination=plan.destination,inputs=sent,input_kind=runner.last_input_kind,
            taps=sent if runner.last_input_kind=='tap' else 0,drags=sent if runner.last_input_kind=='joystick' else 0,processing=processing,
            first_input_seconds=runner.first_warning_input_at-capture.started if sent else None,
            warning_seconds=runner.warning_observed_at-capture.started if runner.warning_observed_at is not None else None,
            frame_age=time.monotonic()-runner.capture_started,detection=dict(runner.avoidance.diagnostic)))
        changed=len(checks)==1 or checks[-2]['state']!=plan.state
        frames.append(image if save_frames and (sent or changed) else None)
    runner.record_warning=record
    if native_size:
        # Preparation is outside the timed trial. Temporary raw frames avoid
        # expensive compression/decompression and retain identical pixels/time.
        capture.raw_spool=True
        capture.prepare()
    capture.thread.start()
    # Native-frame disk prefetch happens before the source clock starts.
    # A slow cold read must not start the two-second live starvation check
    # before the prepared feed has published its first frame.
    if not capture.ready.wait(30):
        capture.close()
        raise RuntimeError('Prepared recording did not become ready; replay incomplete')
    if capture.error:raise RuntimeError(capture.error)
    if combat_loop:
        # Ordered runs learn these face patches before pressing Go. Reproduce
        # that setup from the visible recorded list, not a catalog portrait.
        snapshot=normalized(capture.latest()[0])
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
    restore_attribution=None
    if combat_loop:
        original_check=runner.control.check
        def check():
            original_check()
            if capture.done.is_set():raise Stopped()
        runner.control.check=check
    try:
        if combat_loop or not capture.done.is_set():
            restore_attribution=attribute_movement_dispatches(runner,device)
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
        if direct_hold:capture.joystick_touch=None
        runner.map_tracker.close();runner.warning_scanner.close();capture.close()
        if live_diagnostics:runner.diagnostics.close()
        # The recorder closure captures runner; retaining it on runner creates
        # a cycle holding the map and frame buffers after every replay. Break
        # that cycle before the next timed trial rather than waiting for GC.
        runner.record_warning=None
        if restore_attribution:restore_attribution()
    if capture.error:raise RuntimeError(capture.error)
    output.mkdir(parents=True,exist_ok=True)
    for i,(row,image) in enumerate(zip(checks,frames)):
        if image is not None:
            row['image']=f'frame-{i:03}.png';image.save(output/row['image'])
    result=dict(source=path.name,clip_start=start,clip_end=end,feed_max_fps=max_fps,source_delay=source_delay,native_size=native_size,live_diagnostics=live_diagnostics,checks=checks,taps=device.taps,swipes=device.swipes,inputs=device.inputs,
        directional_intervals=directional_intervals(device.inputs),recording_feed=capture.stats(),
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
    p.add_argument('--source-delay',type=float,default=0.,help='Delay delivery while retaining original source timestamps.')
    p.add_argument('--native-size',nargs=2,type=int,help='Replay native capture dimensions; prepare export scaling before timing.')
    p.add_argument('--transform',nargs=6,type=float,help='Measured 2x3 affine transform from crop to normalized viewport.')
    p.add_argument('--direct-hold',action='store_true',help='Record the production held joystick contact instead of simulated swipes.')
    p.add_argument('--combat-loop',action='store_true',help='Include normal boss-list and panel checks; selected row must be visible initially.')
    p.add_argument('--boss-index',type=int,default=0,help='Zero-based boss row for combat-loop replay.')
    p.add_argument('--live-diagnostics',action='store_true',help='Include normal health reads and diagnostic compression cost.')
    args=p.parse_args()
    replay(args.video,args.crop,args.start,args.end,args.output,not args.no_frames,
           np.array(args.transform,np.float32).reshape(2,3) if args.transform else None,
           catalog_id=args.catalog_id,max_fps=args.max_fps,direct_hold=args.direct_hold,
           combat_loop=args.combat_loop,boss_index=args.boss_index,source_delay=args.source_delay,
           native_size=tuple(args.native_size) if args.native_size else None,live_diagnostics=args.live_diagnostics)
