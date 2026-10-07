"""scrcpy 5 frame boundaries and encoder timestamps, without a control channel.

Protocol: Genymobile/scrcpy v5.0, server device/Streamer.java.
The two high flag bits changed in v5; these constants match the pinned helper.
"""
import struct

CONFIG=1 << 62
KEY_FRAME=1 << 61
PTS_MASK=KEY_FRAME-1


class VideoPackets:
    def __init__(self):self.buffer=bytearray()

    def feed(self,chunk):
        self.buffer.extend(chunk)
        while len(self.buffer)>=12:
            flags,size=struct.unpack_from('>QI',self.buffer)
            if flags & (1 << 63) or not 0<size<=16*1024*1024:
                raise ValueError('Invalid video frame header')
            if len(self.buffer)<12+size:return
            payload=bytes(self.buffer[12:12+size]);del self.buffer[:12+size]
            yield flags & PTS_MASK,bool(flags & CONFIG),payload


class FrameClock:
    """Estimate source age; receipt time must not make an old frame fresh again.

    Android uptime calibration includes a conservative round-trip allowance.
    If its clock domain does not match the encoder, relative PTS detects added
    backlog but cannot measure the initial transport delay; report that limit.
    """
    def __init__(self,offset=None,uncertainty=None):
        self.offset=offset;self.uncertainty=uncertainty
        self.relative_offset=None;self.mode=None;self.last_pts=None

    def timestamp(self,pts,received):
        seconds=pts/1_000_000
        if self.last_pts is not None and pts<=self.last_pts:return None
        self.last_pts=pts
        if self.mode is None:
            age=received-(seconds+self.offset) if self.offset is not None else None
            self.mode='android-uptime estimate' if age is not None and 0<=age<5 else 'relative PTS; initial delay unknown'
        if self.mode=='android-uptime estimate':
            stamp=seconds+self.offset
            if stamp>received+.05:raise ValueError('Video source clock moved into the future')
            return min(stamp,received)
        offset=received-seconds
        self.relative_offset=offset if self.relative_offset is None else min(self.relative_offset,offset)
        return min(received,seconds+self.relative_offset)
