"""Local Android video; direct fishing taps and renewable combat joystick input."""
from __future__ import annotations

import hashlib
import re
import secrets
import select
import socket
import struct
import subprocess
import threading
import time
from fractions import Fraction

from .adb import DeviceError, LiveCapture
from .config import assets
from .video_packets import VideoPackets,FrameClock

SERVER_VERSION = '5.0'
SERVER_SHA256 = '26cbc9ad0aced6c2282455bef4fb43462605c1f8758c74b4ab1dbf818c229daa'
COMBAT_MAX_FPS = 20


class DelayedVideo(DeviceError):
    """A connected encoder is no longer delivering usable combat frames."""


class InputNotReady(DeviceError):
    """No touch bytes were sent; wait for a fresh connection and observation."""


class FreshnessWatch:
    def __init__(self):
        self.delayed_since = None

    def observe(self, captured, now):
        # Keep the capture/dispatch freshness limits intact. Reconnect a feed
        # that would otherwise remain connected but starve both vision workers.
        if now-captured <= .4:
            self.delayed_since = None
        elif self.delayed_since is None:
            self.delayed_since = now
        elif now-self.delayed_since >= 1.25:
            raise DelayedVideo('video frames remained over 0.4 seconds old')


def available_video(connection,first,stopped):
    """Drain only bytes already waiting, before converting an outdated picture.

    The zero-time poll never waits for another frame. Bound both the batch and
    its duration so a busy socket cannot postpone publication indefinitely.
    """
    chunks=[first];ended=False;deadline=time.monotonic()+.015
    for _ in range(8):
        if stopped.is_set() or time.monotonic()>=deadline:break
        if not select.select([connection],[],[],0)[0]:break
        chunk=connection.recv(65536)
        if not chunk:
            ended=True;break
        chunks.append(chunk)
    return b''.join(chunks),ended


def server_file():
    path = assets() / 'capture' / f'scrcpy-server-v{SERVER_VERSION}.jar'
    if hashlib.sha256(path.read_bytes()).hexdigest() != SERVER_SHA256:
        raise DeviceError('The bundled video capture helper failed its integrity check.')
    return path


class FastCapture:
    """No audio, clipboard, account access, or external server.

    Touch is opt-in: fishing taps or combat joystick contact. Combat retains
    native resolution; fishing uses its own reduced-size capture mode.

    Only the newest decoded image is published. Startup and cleanup belong to
    the worker, so stopping during an ADB operation cannot orphan a later socket.
    """
    def __init__(self, adb, size, *, touch=False, joystick=False, max_fps=None):
        self.adb, self.size = adb, size
        self.touch = touch
        self.joystick = joystick
        self.max_fps=(COMBAT_MAX_FPS if joystick else 30) if max_fps is None else max_fps
        if not isinstance(self.max_fps,int) or not 1<=self.max_fps<=60:
            raise ValueError('Capture frame rate must be an integer from 1 to 60.')
        self.joystick_point = None
        self.touch_connection = None
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.frame = None
        self.fallback = None
        self.status = None
        self.error = None
        self.process = None
        self.connection = None
        self.port = None
        self.remote_pid = None
        self.log_thread = None
        self.clock=FrameClock()
        self.source_age=None
        self.decoded_frames=0
        self.usable_frames=0
        self.stale_conversions_skipped=0
        self.reconnections=0
        self.last_recovery=None
        self.scid = f'{secrets.randbits(31):08x}'
        self.thread = threading.Thread(target=self._run, daemon=True, name='Direct LDPlayer video')
        self.thread.start()

    def latest(self, after=0., max_age=.4):
        with self.lock:
            frame, fallback = self.frame, self.fallback
            if self.touch and self.touch_connection is None:return None
        if self.stopped.is_set():
            return None
        if fallback is not None:
            self.error = fallback.error
            return fallback.latest(after, max_age)
        if frame is None or frame[1] <= after or time.monotonic()-frame[1] > max_age:
            return None
        return frame

    def _check(self):
        if self.stopped.is_set():
            raise InterruptedError('Capture stopped')

    def _read_log(self):
        # The PID is printed by our shell before exec, not inferred from a name.
        try:
            for raw in self.process.stdout:
                line = raw.decode(errors='replace').strip()
                match = re.fullmatch(r'MINI_LEGION_VIDEO_PID=(\d+)', line)
                if match:
                    self.remote_pid = int(match[1])
        except (OSError, ValueError):
            pass

    def _open(self):
        path = server_file()
        remote = f'/data/local/tmp/mini-legion-video-{SERVER_VERSION}.jar'
        self.adb.run('push', path, remote, timeout=4)
        self._check()
        samples=[]
        for _ in range(3):
            started=time.monotonic()
            try:uptime=float(self.adb.run('shell','cat','/proc/uptime',timeout=2).split()[0])
            except (DeviceError,ValueError,IndexError):break
            ended=time.monotonic();self._check()
            samples.append((ended-started,started-uptime-.01))
        if samples:
            roundtrip,offset=min(samples)
            self.clock=FrameClock(offset,roundtrip+.02)
        self.port = int(self.adb.run('forward', 'tcp:0', f'localabstract:scrcpy_{self.scid}', timeout=3))
        self._check()
        # These shell tokens are constants or generated hex; no user text is
        # interpolated. ADB path and device serial remain separate argv entries.
        command = (f'echo MINI_LEGION_VIDEO_PID=$$; CLASSPATH={remote} exec app_process / '
                   f'com.genymobile.scrcpy.Server {SERVER_VERSION} scid={self.scid} '
                   f'tunnel_forward=true audio=false control={str(self.touch or self.joystick).lower()} clipboard_autosync=false '
                   'cleanup=false power_on=false send_device_meta=false send_dummy_byte=false '
                   'send_stream_meta=false send_frame_meta=true video_bit_rate=6000000 '
                   + f'max_fps={self.max_fps}'
                   # Fishing needs a small, current feed more than native pixels.
                   + (' max_size=960' if self.touch else ''))
        self.process = subprocess.Popen(
            [self.adb.executable, '-s', self.adb.serial, 'shell', command],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.log_thread = threading.Thread(target=self._read_log, daemon=True, name='Video helper status')
        self.log_thread.start()
        deadline = time.monotonic()+5
        while time.monotonic() < deadline:
            self._check()
            try:
                connection = socket.create_connection(('127.0.0.1', self.port), timeout=3)
            except ConnectionRefusedError:
                if self.process.poll() is not None:
                    break
                self.stopped.wait(.05)
                continue
            with self.lock:
                self.connection = connection
            if self.touch or self.joystick:
                control = socket.create_connection(('127.0.0.1', self.port), timeout=.5)
                control.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                with self.lock:self.touch_connection = control
            # An ADB forward may connect before the remote listener is ready.
            # Once bytes arrive, retain this socket; encoder startup can take
            # longer than a short poll interval.
            chunk = connection.recv(65536)
            if chunk:
                return chunk
            connection.close()
            with self.lock:
                self.connection = None
                if self.touch_connection is not None:
                    self.touch_connection.close();self.touch_connection = None
            if self.process.poll() is not None:
                break
            self.stopped.wait(.05)
        raise DeviceError('Direct video helper did not produce a stream.')

    def _stream(self):
        import av
        chunk = self._open()
        self._check()
        self.connection.settimeout(2)
        codec = av.CodecContext.create('h264', 'r')
        codec.thread_count = 1
        packets=VideoPackets()
        last_conversion = 0.
        freshness = FreshnessWatch()
        while chunk:
            self._check()
            chunk,ended=available_video(self.connection,chunk,self.stopped)
            received = time.monotonic()
            newest = None
            captured=None
            for pts,config,payload in packets.feed(chunk):
                if config:
                    codec=av.CodecContext.create('h264','r');codec.thread_count=1
                    codec.extradata=payload
                    continue
                packet=av.Packet(payload)
                packet.pts=pts;packet.dts=pts;packet.time_base=Fraction(1,1_000_000)
                for frame in codec.decode(packet):
                    stamp=self.clock.timestamp(frame.pts,received)
                    if stamp is not None:newest,captured=frame,stamp
                    self.decoded_frames+=1
            if newest is not None and received-last_conversion >= .03:
                freshness.observe(captured,time.monotonic())
                # Decode reference frames, but do not spend more CPU converting
                # an image that every consumer must reject. Drain toward the
                # newest source timestamp without making old pixels look fresh.
                if self.joystick and time.monotonic()-captured>.4:
                    self.stale_conversions_skipped+=1
                    if ended:break
                    chunk=self.connection.recv(65536)
                    continue
                image = newest.to_image().convert('RGB')
                if self.touch:
                    with self.lock:self.input_size=image.size
                elif image.size != self.size:
                    raise DeviceError('Direct video resolution differs from LDPlayer; using full-size capture.')
                if self.joystick:
                    from .vision import prepare_video_frame
                    prepare_video_frame(image)
                with self.lock:
                    self.frame = (image, captured)
                    self.source_age=round(time.monotonic()-captured,3)
                    if self.source_age<=.4:self.usable_frames=getattr(self,'usable_frames',0)+1
                    self.status = f'Capture: direct framed LDPlayer video ({self.clock.mode}).'
                last_conversion = received
            if ended:break
            chunk = self.connection.recv(65536)
        raise DeviceError('Direct video stream ended.')

    def stats(self):
        with self.lock:
            return dict(clock=self.clock.mode,clock_uncertainty_seconds=self.clock.uncertainty,
                        latest_source_age_seconds=self.source_age,decoded_frames=self.decoded_frames,
                        reconnections=self.reconnections,last_recovery=self.last_recovery,
                        usable_frames=self.usable_frames,stale_conversions_skipped=self.stale_conversions_skipped,
                        fallback=self.fallback is not None)

    def tap(self, x, y):
        """Fishing-only direct touch; never silently fall back to slow input.

        scrcpy v5.0 control_msg.c: 32-byte INJECT_TOUCH_EVENT, down then up.
        https://github.com/Genymobile/scrcpy/blob/v5.0/app/src/control_msg.c
        """
        width,height=getattr(self,'input_size',self.size)
        if not (0<=x<width and 0<=y<height):raise DeviceError('Touch outside the game.')
        with self.lock:
            if self.stopped.is_set() or self.touch_connection is None or self.frame is None:
                raise InputNotReady('Fast fishing input is reconnecting; no tap was sent.')
            packets=b''.join(struct.pack('>BBQiiHHHII',2,action,0xffffffffffffffff-1,
                round(x),round(y),width,height,65535 if action==0 else 0,0,0) for action in (0,1))
            try:self.touch_connection.sendall(packets)
            except OSError as exc:
                # sendall may have delivered part or all of the click. Do not
                # turn an uncertain delivery into an automatic duplicate Pull.
                raise DeviceError(f'Fishing input delivery is unknown; stopped to avoid a duplicate tap: {exc}') from exc

    def _joystick_packet(self, action, x, y):
        width,height=self.size
        self.touch_connection.sendall(struct.pack('>BBQiiHHHII',2,action,0xffffffffffffffff-1,
            round(x),round(y),width,height,0 if action==1 else 65535,0,0))

    def joystick_touch(self, action, x, y):
        """Direct contact in the joystick area; MOVE retains the same finger."""
        width,height=self.size
        if action not in (0,1,2) or not (.38*width<=x<=.62*width and .63*height<=y<=.76*height):
            raise DeviceError('Joystick input outside its control area.')
        with self.lock:
            if not self.joystick or self.touch_connection is None:
                if action==1:return
                raise InputNotReady('Joystick connection is not ready.')
            if action!=1 and (self.stopped.is_set() or self.frame is None or time.monotonic()-self.frame[1]>.4):
                raise InputNotReady('Joystick needs a fresh video frame.')
            if action==2 and self.joystick_point is None:
                raise InputNotReady('Joystick contact ended during reconnection.')
            # Remember the point before sendall: partial delivery still needs UP.
            if action!=1:self.joystick_point=(x,y)
            self._joystick_packet(action,x,y)
            if action==1:self.joystick_point=None

    def _cleanup(self):
        with self.lock:
            if self.joystick_point is not None:
                try:self._joystick_packet(1, *self.joystick_point)
                except OSError:pass
                self.joystick_point = None
            connection = self.connection
            control = self.touch_connection
            self.touch_connection = None
            self.connection = None
            self.frame = None
        if control is not None:control.close()
        if connection is not None:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            connection.close()
        if self.process is not None:
            # Closing the video socket normally ends the remote server. On
            # interrupted startup, kill only our recorded PID after checking its
            # exact random session argument (never all app_process processes).
            if self.remote_pid is not None:
                pid = int(self.remote_pid)
                try:
                    self.adb.run('shell',
                        f"if tr '\\0' '\\n' < /proc/{pid}/cmdline 2>/dev/null | grep -qx 'scid={self.scid}'; then kill {pid}; fi",
                        timeout=2)
                except DeviceError:
                    pass
            if self.process.poll() is None:
                self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
            if self.log_thread is not None:
                self.log_thread.join(timeout=1)
            self.process.stdout.close()
        if self.port is not None:
            try:
                self.adb.run('forward', '--remove', f'tcp:{self.port}', timeout=2)
            except DeviceError:
                pass
            self.port = None

    def _run(self):
        failure = None
        consecutive_failures = 0
        while not self.stopped.is_set():
            delayed = False
            previous_usable = self.usable_frames
            try:
                self._stream()
            except DelayedVideo as exc:
                failure = str(exc)
                delayed = True
            except Exception as exc:
                failure = str(exc)
            finally:
                self._cleanup()
            if self.stopped.is_set():break
            if self.touch or self.joystick:
                # A stream of stale decoded frames is not a successful recovery.
                # Require a useful run of fresh frames before resetting retries.
                consecutive_failures = 1 if self.usable_frames-previous_usable>=20 else consecutive_failures+1
                if consecutive_failures>=3:
                    activity='Fishing' if self.touch else 'Joystick'
                    self.error = f'{activity} connection failed after 3 consecutive attempts: {failure}'
                    self.status = self.error
                    return
            elif not delayed:
                break
            # Retry only our helper connection, never LDPlayer or the game.
            # No stale image is relabeled as fresh. Fishing and joystick modes
            # need a control socket and cannot use a video-only fallback.
            self.reconnections += 1
            self.last_recovery = failure
            activity='Fishing' if self.touch else 'Joystick'
            self.status = (f'{activity} connection interrupted ({failure}); reconnecting automatically '
                           f'({consecutive_failures}/2).' if self.touch or self.joystick else
                           'Capture delayed: avoidance has no fresh video. Reconnecting the video feed automatically.')
            if self.stopped.wait(.5*consecutive_failures if self.touch or self.joystick else .5):
                return
            self.scid = f'{secrets.randbits(31):08x}'
            self.remote_pid = None
            self.process = None
            self.log_thread = None
            self.clock = FrameClock()
            self.source_age = None
        with self.lock:
            if self.stopped.is_set():
                return
            if self.touch or self.joystick:return
            self.status = f'Capture: direct feed unavailable ({failure}); using slower screenrecord fallback.'
            try:
                self.fallback = LiveCapture(self.adb.executable, self.adb.serial, self.size)
            except Exception as exc:
                self.error = str(exc)
                self.status = f'Capture: video unavailable ({exc}); using screenshots.'

    def close(self):
        self.stopped.set()
        with self.lock:
            if getattr(self,'joystick_point',None) is not None and self.touch_connection is not None:
                try:self._joystick_packet(1,*self.joystick_point)
                except OSError:pass
                self.joystick_point=None
            connection, fallback = self.connection, self.fallback
            self.frame = None
        if connection is not None:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if fallback is not None:
            fallback.close()
        self.thread.join(timeout=5)
