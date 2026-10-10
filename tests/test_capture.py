import hashlib
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from legion.adb import DeviceError
from legion.capture import FastCapture, FreshnessWatch, DelayedVideo, available_video, server_file, SERVER_SHA256


class CaptureTests(unittest.TestCase):
    def test_stale_decoded_frames_cannot_reset_reconnect_budget(self):
        def stale(capture):
            capture.decoded_frames+=100
            raise DelayedVideo('only stale video')
        with patch.object(FastCapture,'_stream',stale),patch.object(FastCapture,'_cleanup'):
            capture=FastCapture(SimpleNamespace(),(900,1600),joystick=True)
            capture.thread.join(4)
            self.assertFalse(capture.thread.is_alive())
            self.assertEqual(capture.reconnections,2)
            self.assertIn('3 consecutive attempts',capture.error)
            capture.close()

    def test_backlogged_video_skips_conversion_but_decodes_until_fresh(self):
        import struct
        from legion.video_packets import FrameClock
        old=Mock(pts=10_000_000);fresh=Mock(pts=11_000_000)
        fresh.to_image.return_value=Image.new('RGB',(32,48),'blue')
        codec=Mock();codec.decode.side_effect=[[old],[fresh]]
        fake_av=SimpleNamespace(CodecContext=SimpleNamespace(create=Mock(return_value=codec)),Packet=Mock())
        capture=object.__new__(FastCapture);capture.joystick=True;capture.touch=False
        capture.lock=threading.Lock();capture.stopped=threading.Event();capture.frame=None
        capture.size=(32,48);capture.clock=FrameClock(100,.06);capture.decoded_frames=0
        capture.usable_frames=0;capture.stale_conversions_skipped=0;capture.connection=Mock()
        now=[111.]
        def receive(_):
            if capture.decoded_frames==1:
                self.assertIsNone(capture.frame);now[0]=111.05
                return struct.pack('>QI',11_000_000,3)+b'new'
            self.assertEqual(capture.frame[1],111.)
            return b''
        capture.connection.recv.side_effect=receive
        with patch.dict('sys.modules',{'av':fake_av}), \
             patch.object(capture,'_open',return_value=struct.pack('>QI',10_000_000,3)+b'old'), \
             patch('legion.capture.available_video',side_effect=lambda c,first,s:(first,False)), \
             patch('legion.capture.time.monotonic',side_effect=lambda:now[0]):
            with self.assertRaisesRegex(DeviceError,'stream ended'):capture._stream()
        old.to_image.assert_not_called();fresh.to_image.assert_called_once()
        self.assertEqual(capture.stale_conversions_skipped,1)
        self.assertEqual(capture.usable_frames,1)

    def test_prepared_video_shares_normalization_without_caching_mutable_screenshots(self):
        from legion.vision import normalized,prepare_video_frame
        image=Image.new('RGB',(900,1600),'red')
        expected=normalized(image)
        self.assertIs(prepare_video_frame(image),image)
        self.assertIs(normalized(image),normalized(image))
        self.assertEqual(normalized(image).tobytes(),expected.tobytes())
        editable=Image.new('RGB',(900,1600),'red')
        self.assertEqual(normalized(editable).getpixel((0,0)),(255,0,0))
        editable.paste('blue',(0,0,900,1600))
        self.assertEqual(normalized(editable).getpixel((0,0)),(0,0,255))
        native=Image.new('RGB',(780,1387))
        self.assertIs(prepare_video_frame(native),native)
        self.assertFalse(hasattr(native,'_legion_normalized_frame'))

    def test_joystick_startup_failure_recovers_a_usable_control_socket(self):
        connected=threading.Event();release=threading.Event();attempts=[]
        def stream(capture):
            attempts.append(capture.scid)
            if len(attempts)==1:raise DeviceError('Direct video helper did not produce a stream.')
            with capture.lock:
                capture.touch_connection=Mock();capture.frame=('fresh',100)
            connected.set();release.wait(3);capture.stopped.set()
        with patch.object(FastCapture,'_stream',stream),patch.object(FastCapture,'_cleanup'),patch('legion.capture.LiveCapture') as fallback:
            capture=FastCapture(SimpleNamespace(),(900,1600),joystick=True)
            try:
                self.assertTrue(connected.wait(3))
                self.assertEqual(capture.reconnections,1);self.assertNotEqual(*attempts)
                with patch('legion.capture.time.monotonic',return_value=100.1):
                    capture.joystick_touch(0,450,1115)
                    capture.joystick_touch(2,390,1075)
                    capture.joystick_touch(1,390,1075)
                self.assertEqual(capture.touch_connection.sendall.call_count,3)
            finally:release.set();capture.close()
            fallback.assert_not_called()

    def test_joystick_exhaustion_requests_stage_recovery_instead_of_video_only(self):
        from legion.engine import Runner,RunError
        with patch.object(FastCapture,'_stream',side_effect=DeviceError('no stream')) as stream,patch.object(FastCapture,'_cleanup'),patch('legion.capture.LiveCapture') as fallback:
            capture=FastCapture(SimpleNamespace(),(900,1600),joystick=True)
            try:
                capture.thread.join(4)
                self.assertFalse(capture.thread.is_alive());self.assertEqual(stream.call_count,3)
                self.assertIn('Joystick connection failed',capture.error)
                runner=object.__new__(Runner);runner.control=Mock();runner.live_capture=capture
                with self.assertRaisesRegex(RunError,'rebuilding the capture/control'):
                    runner.screen()
                fallback.assert_not_called()
            finally:capture.close()

    def test_travel_factory_enables_continuous_joystick_control(self):
        from legion.adb import Adb
        adb=Adb('adb.exe','device')
        with patch('legion.capture.FastCapture') as capture:
            adb.start_travel_capture((900,1600))
            capture.assert_called_once_with(adb,(900,1600),max_fps=20,joystick=True)

    def test_travel_rate_does_not_enable_touch_or_change_fishing(self):
        adb=SimpleNamespace(executable='adb.exe',serial='device',run=Mock())
        adb.run.side_effect=lambda *args,**kw: b'1234' if args[0]=='forward' else b'100 20'
        for options,rate,control,reduced in (({'max_fps':20},20,False,False),
                                              ({'joystick':True},20,True,False),
                                              ({'touch':True},30,True,True)):
            connection=Mock();connection.recv.return_value=b'video'
            with patch('legion.capture.threading.Thread'), \
                 patch('legion.capture.socket.create_connection',return_value=connection), \
                 patch('legion.capture.subprocess.Popen') as process:
                capture=FastCapture(adb,(900,1600),**options)
                self.assertEqual(capture._open(),b'video')
                command=process.call_args.args[0][-1]
                self.assertIn(f'max_fps={rate}',command)
                self.assertIn(f'control={str(control).lower()}',command)
                self.assertEqual('max_size=960' in command,reduced)
                capture.close()

    def test_direct_joystick_contact_packets_and_reconnect_guard(self):
        import struct
        from legion.capture import InputNotReady
        capture=object.__new__(FastCapture)
        capture.size=(900,1600);capture.joystick=True;capture.joystick_point=None
        capture.lock=threading.Lock();capture.stopped=threading.Event()
        capture.touch_connection=Mock();capture.frame=('fresh',10)
        with patch('legion.capture.time.monotonic',return_value=10.1):
            capture.joystick_touch(0,450,1115)
            capture.joystick_touch(2,390,1075)
            capture.joystick_touch(2,400,1060)
            capture.joystick_touch(1,400,1060)
            with self.assertRaises(InputNotReady):capture.joystick_touch(2,400,1060)
            with self.assertRaises(DeviceError):capture.joystick_touch(0,750,900)
        rows=[struct.unpack('>BBQiiHHHII',call.args[0]) for call in capture.touch_connection.sendall.call_args_list]
        self.assertEqual([r[1] for r in rows],[0,2,2,1])
        self.assertEqual([r[7] for r in rows],[65535,65535,65535,0])
        self.assertTrue(all(r[5:7]==(900,1600) for r in rows))
        with patch('legion.capture.time.monotonic',return_value=11):
            with self.assertRaises(InputNotReady):capture.joystick_touch(0,450,1115)

    def test_fishing_startup_failure_reconnects_without_slow_fallback(self):
        calls=[];connected=threading.Event();release=threading.Event()
        def stream(capture):
            calls.append(capture.scid)
            if len(calls)==1:raise DeviceError('Direct video helper did not produce a stream.')
            with capture.lock:
                capture.touch_connection=Mock();capture.frame=('fresh',100)
            connected.set();release.wait(2);capture.stopped.set()
        with patch.object(FastCapture,'_stream',stream),patch.object(FastCapture,'_cleanup'),patch('legion.capture.LiveCapture') as fallback:
            capture=FastCapture(SimpleNamespace(),(900,1600),touch=True)
            try:
                self.assertTrue(connected.wait(3));self.assertEqual(capture.reconnections,1)
                self.assertNotEqual(calls[0],calls[1])
                with patch('legion.capture.time.monotonic',return_value=100.1):
                    self.assertEqual(capture.latest(),('fresh',100))
            finally:release.set();capture.close()
            fallback.assert_not_called()

    def test_fishing_persistent_failure_is_bounded_and_never_uses_fallback(self):
        with patch.object(FastCapture,'_stream',side_effect=DeviceError('no stream')) as stream,patch.object(FastCapture,'_cleanup'),patch('legion.capture.LiveCapture') as fallback:
            capture=FastCapture(SimpleNamespace(),(900,1600),touch=True);capture.thread.join(4)
            self.assertFalse(capture.thread.is_alive());self.assertEqual(stream.call_count,3)
            self.assertEqual(capture.reconnections,2);self.assertIn('3 consecutive attempts',capture.error)
            self.assertIsNone(capture.latest());fallback.assert_not_called();capture.close()

    def test_stop_during_fishing_reconnect_cancels_retries(self):
        failed=threading.Event()
        def stream(capture):failed.set();raise DeviceError('no stream')
        with patch.object(FastCapture,'_stream',stream),patch.object(FastCapture,'_cleanup'),patch('legion.capture.LiveCapture') as fallback:
            capture=FastCapture(SimpleNamespace(),(900,1600),touch=True)
            self.assertTrue(failed.wait(2));capture.close()
            self.assertFalse(capture.thread.is_alive());fallback.assert_not_called()

    def test_queued_video_is_drained_without_waiting_or_unbounded_reads(self):
        connection=Mock();stop=threading.Event()
        connection.recv.side_effect=[b'next',b'newest']
        with patch('legion.capture.select.select',side_effect=[([connection],[],[]),([connection],[],[]),([],[],[])]) as poll:
            data,ended=available_video(connection,b'first',stop)
        self.assertEqual(data,b'firstnextnewest');self.assertFalse(ended)
        self.assertTrue(all(call.args[-1]==0 for call in poll.call_args_list))
        connection.recv=Mock(return_value=b'x')
        with patch('legion.capture.time.monotonic',return_value=10), \
                patch('legion.capture.select.select',return_value=([connection],[],[])):
            data,ended=available_video(connection,b'first',stop)
        self.assertEqual(connection.recv.call_count,8);self.assertEqual(data,b'first'+b'x'*8)

    def test_video_drain_keeps_final_bytes_and_obeys_stop(self):
        connection=Mock();stop=threading.Event();connection.recv.return_value=b''
        with patch('legion.capture.select.select',return_value=([connection],[],[])):
            self.assertEqual(available_video(connection,b'last frame',stop),(b'last frame',True))
            connection.recv.reset_mock();stop.set()
            self.assertEqual(available_video(connection,b'last frame',stop),(b'last frame',False))
            connection.recv.assert_not_called()

    def test_connected_but_stale_feed_requests_recovery_without_retimestamping(self):
        watch=FreshnessWatch()
        watch.observe(10.,10.7)
        watch.observe(10.5,11.2)
        with self.assertRaises(DelayedVideo):watch.observe(11.3,12.)
        watch=FreshnessWatch()
        watch.observe(10.,10.7)
        watch.observe(11.,11.1)
        watch.observe(11.5,12.2)
        watch.observe(12.,12.7)

    def test_delayed_stream_reconnects_and_stop_never_starts_fallback(self):
        calls=[]
        def stream(capture):
            calls.append(capture.scid)
            if len(calls)==1:raise DelayedVideo('stalled source')
            capture.stopped.set()
        with patch.object(FastCapture,'_stream',stream),patch.object(FastCapture,'_cleanup') as cleanup, \
                patch('legion.capture.LiveCapture') as fallback:
            capture=FastCapture(SimpleNamespace(),(900,1600))
            capture.thread.join(3)
            self.assertFalse(capture.thread.is_alive())
            self.assertEqual(capture.reconnections,1)
            self.assertEqual(capture.last_recovery,'stalled source')
            self.assertEqual(len(calls),2)
            self.assertNotEqual(calls[0],calls[1])
            self.assertEqual(cleanup.call_count,2)
            fallback.assert_not_called()

    def test_complete_encoder_packet_is_published_without_waiting_for_next_frame(self):
        import av
        import struct
        from fractions import Fraction
        from legion.video_packets import CONFIG, KEY_FRAME, FrameClock
        encoder=av.CodecContext.create('libx264','w')
        encoder.width=32;encoder.height=48;encoder.pix_fmt='yuv420p'
        encoder.time_base=Fraction(1,1_000_000);encoder.framerate=Fraction(30,1)
        encoder.options={'preset':'ultrafast','tune':'zerolatency'}
        encoder.flags|=av.codec.context.Flags.global_header;encoder.open()
        frame=av.VideoFrame.from_image(Image.new('RGB',(32,48),'red'))
        frame.pts=10_000_000;frame.time_base=encoder.time_base
        encoded=encoder.encode(frame)
        self.assertEqual(len(encoded),1)
        config=encoder.extradata;payload=bytes(encoded[0])
        raw=(struct.pack('>QI',CONFIG,len(config))+config+
             struct.pack('>QI',KEY_FRAME|frame.pts,len(payload))+payload)
        capture=object.__new__(FastCapture);capture.joystick=False
        capture.lock=threading.Lock();capture.stopped=threading.Event()
        capture.frame=None;capture.size=(32,48);capture.touch=False;capture.clock=FrameClock(100,.06)
        capture.decoded_frames=0;capture.connection=Mock()
        def receive(_):
            # A raw H264 parser can wait for the following picture boundary.
            # The framed reader must already have published this first picture.
            self.assertIsNotNone(capture.frame)
            image,captured=capture.frame
            self.assertEqual(image.size,(32,48));self.assertEqual(captured,110)
            self.assertGreater(image.getpixel((10,10))[0],240)
            return b''
        capture.connection.recv.side_effect=receive
        with patch.object(capture,'_open',return_value=raw),patch('legion.capture.time.monotonic',return_value=110.2), \
                patch('legion.capture.select.select',return_value=([],[],[])):
            with self.assertRaisesRegex(DeviceError,'stream ended'):capture._stream()
        self.assertEqual(capture.decoded_frames,1)
        self.assertEqual(capture.source_age,.2)

    def test_bundled_helper_matches_pinned_official_release(self):
        self.assertEqual(hashlib.sha256(server_file().read_bytes()).hexdigest(), SERVER_SHA256)

    def test_duplicate_stale_and_stopped_frames_cannot_be_used(self):
        capture = object.__new__(FastCapture)
        capture.lock = threading.Lock(); capture.stopped = threading.Event()
        capture.frame = (Image.new('RGB', (30, 40)), 10.)
        capture.fallback = None
        capture.touch = False
        with patch('legion.capture.time.monotonic', return_value=10.2):
            self.assertIsNotNone(capture.latest(after=9))
            self.assertIsNone(capture.latest(after=10))
        with patch('legion.capture.time.monotonic', return_value=10.5):
            self.assertIsNone(capture.latest())
        capture.stopped.set()
        with patch('legion.capture.time.monotonic', return_value=10.2):
            self.assertIsNone(capture.latest())

    def test_failed_direct_stream_announces_and_uses_fallback(self):
        fallback = Mock(); fallback.error = None
        fallback.latest.return_value = ('fresh', 20)
        with patch.object(FastCapture, '_stream', side_effect=DeviceError('unavailable')), \
                patch.object(FastCapture, '_cleanup'), \
                patch('legion.capture.LiveCapture', return_value=fallback):
            capture = FastCapture(SimpleNamespace(executable='adb', serial='local'), (900, 1600))
            capture.thread.join(2)
            self.assertFalse(capture.thread.is_alive())
            self.assertIn('slower screenrecord fallback', capture.status)
            self.assertEqual(capture.latest(19, .2), ('fresh', 20))
            fallback.latest.assert_called_once_with(19, .2)
            capture.close()
            fallback.close.assert_called_once()
            self.assertIsNone(capture.latest())

    def test_stop_during_startup_cannot_launch_a_fallback_later(self):
        entered = threading.Event(); release = threading.Event()
        def blocked(capture):
            entered.set(); release.wait(2); capture._check()
        with patch.object(FastCapture, '_stream', blocked), \
                patch.object(FastCapture, '_cleanup') as cleanup, \
                patch('legion.capture.LiveCapture') as fallback:
            capture = FastCapture(SimpleNamespace(), (900, 1600))
            self.assertTrue(entered.wait(2))
            capture.stopped.set(); release.set(); capture.close()
            self.assertFalse(capture.thread.is_alive())
            fallback.assert_not_called(); cleanup.assert_called_once()

    def test_fallback_start_failure_remains_available_to_screenshot_caller(self):
        with patch.object(FastCapture, '_stream', side_effect=DeviceError('no stream')), \
                patch.object(FastCapture, '_cleanup'), \
                patch('legion.capture.LiveCapture', side_effect=OSError('ADB unavailable')):
            capture = FastCapture(SimpleNamespace(executable='adb', serial='local'), (900, 1600))
            capture.thread.join(2)
            self.assertEqual(capture.error, 'ADB unavailable')
            self.assertIn('using screenshots', capture.status)
            self.assertIsNone(capture.latest())
            capture.close()

    def test_cleanup_only_addresses_its_pid_session_and_forward(self):
        capture = object.__new__(FastCapture)
        capture.lock = threading.Lock(); capture.connection = Mock(); connection = capture.connection
        capture.frame = ('old', 0); capture.process = Mock(); capture.process.poll.return_value = 0
        capture.remote_pid = 1234; capture.scid = '0123abcd'; capture.port = 43210
        capture.log_thread = None; capture.adb = Mock()
        capture.touch_connection=None;capture.joystick_point=None
        capture._cleanup()
        self.assertIsNone(capture.connection); self.assertIsNone(capture.frame)
        connection.close.assert_called_once()
        commands = [call.args for call in capture.adb.run.call_args_list]
        self.assertIn('/proc/1234/cmdline', commands[0][1])
        self.assertIn("grep -qx 'scid=0123abcd'", commands[0][1])
        self.assertIn('kill 1234', commands[0][1])
        self.assertEqual(commands[1], ('forward', '--remove', 'tcp:43210'))
        self.assertIsNone(capture.port)


if __name__ == '__main__':
    unittest.main()
