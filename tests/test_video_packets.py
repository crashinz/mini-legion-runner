import struct
import unittest
from legion.video_packets import VideoPackets,FrameClock,CONFIG,KEY_FRAME


class VideoPacketTests(unittest.TestCase):
    def test_split_and_coalesced_packets_keep_v5_flags_and_timestamp(self):
        raw=struct.pack('>QI',CONFIG,3)+b'cfg'+struct.pack('>QI',KEY_FRAME|123456,5)+b'frame'
        packets=VideoPackets();out=[]
        for byte in raw:out.extend(packets.feed(bytes([byte])))
        self.assertEqual(out,[(0,True,b'cfg'),(123456,False,b'frame')])
        self.assertEqual(list(VideoPackets().feed(raw)),out)

    def test_malformed_length_or_unexpected_session_fails_without_large_buffer(self):
        for flags,size in [(0,0),(0,20*1024*1024),(1<<63,20)]:
            with self.assertRaises(ValueError):list(VideoPackets().feed(struct.pack('>QI',flags,size)))

    def test_device_timestamp_exposes_encoding_delay_and_later_backlog(self):
        clock=FrameClock(offset=100,uncertainty=.06)
        self.assertAlmostEqual(clock.timestamp(10_000_000,110.7),110)
        self.assertEqual(clock.mode,'android-uptime estimate')
        self.assertAlmostEqual(clock.timestamp(10_100_000,111.2),110.1)
        self.assertIsNone(clock.timestamp(10_100_000,111.3))

    def test_unknown_clock_domain_is_labelled_and_does_not_refresh_backlog(self):
        clock=FrameClock(offset=100)
        self.assertEqual(clock.timestamp(10_000_000,510),510)
        self.assertIn('initial delay unknown',clock.mode)
        self.assertAlmostEqual(clock.timestamp(10_100_000,511),510.1)

    def test_clock_jump_cannot_authorize_future_frame(self):
        clock=FrameClock(offset=100);clock.timestamp(10_000_000,110.1)
        with self.assertRaises(ValueError):clock.timestamp(20_000_000,110.2)
