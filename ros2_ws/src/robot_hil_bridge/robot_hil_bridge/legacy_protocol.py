"""Wire-compatible with the existing STM32F103RCTx communication experiment."""

from binascii import crc_hqx
from dataclasses import dataclass
import struct

HEADER = b'\xa5\x5a'
STATUS_TYPE = 2
STATUS_BODY = struct.Struct('<BBBhhB')


def crc(data):
    return crc_hqx(data, 0xffff)


def probe_command(sequence):
    """The historical protocol has no enable flag. Probe with all-zero wheel values."""
    body = struct.pack('<BBBhhhh', sequence, 1, 8, 0, 0, 0, 0)
    return HEADER + body + struct.pack('<H', crc(body))


@dataclass(frozen=True)
class Status:
    sequence: int
    pwm_left: int
    pwm_right: int
    active: bool


class StatusDecoder:
    def __init__(self):
        self.buffer = bytearray()
        self.crc_errors = 0
        self.invalid_frames = 0

    def feed(self, data):
        self.buffer.extend(data)
        frames = []
        frame_size = len(HEADER) + STATUS_BODY.size + 2
        while True:
            start = self.buffer.find(HEADER)
            if start < 0:
                self.buffer[:] = HEADER[:1] if self.buffer.endswith(HEADER[:1]) else b''
                return frames
            del self.buffer[:start]
            if len(self.buffer) < 5:
                return frames
            if self.buffer[3] != STATUS_TYPE or self.buffer[4] != 5:
                self.invalid_frames += 1
                del self.buffer[0]
                continue
            if len(self.buffer) < frame_size:
                return frames
            body = self.buffer[2:frame_size - 2]
            expected, = struct.unpack_from('<H', self.buffer, frame_size - 2)
            if crc(body) != expected:
                self.crc_errors += 1
                del self.buffer[0]
                continue
            del self.buffer[:frame_size]
            sequence, _, _, left, right, active = STATUS_BODY.unpack(body)
            if active not in (0, 1) or max(abs(left), abs(right)) > 1000:
                self.invalid_frames += 1
                continue
            frames.append(Status(sequence, left, right, bool(active)))
