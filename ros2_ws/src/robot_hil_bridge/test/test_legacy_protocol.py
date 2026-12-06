import struct

from robot_hil_bridge.legacy_protocol import crc, probe_command, Status, StatusDecoder


def frame(seq=7, left=0, right=0, active=1):
    body = struct.pack('<BBBhhB', seq, 2, 5, left, right, active)
    return b'\xa5\x5a' + body + struct.pack('<H', crc(body))


def test_legacy_crc_and_zero_command():
    assert crc(b'123456789') == 0x29b1
    command = probe_command(255)
    assert len(command) == 15
    assert command[:5] == b'\xa5\x5a\xff\x01\x08'
    assert command[5:13] == bytes(8)
    assert int.from_bytes(command[13:], 'little') == crc(command[2:13])


def test_partial_and_joined():
    decoder = StatusDecoder()
    assert decoder.feed(b'noise\xa5') == []
    assert decoder.feed(frame()[1:7]) == []
    assert decoder.feed(frame()[7:] + frame(8, 10, -20)) == [
        Status(7, 0, 0, True), Status(8, 10, -20, True),
    ]


def test_resync_and_invalid_output():
    decoder = StatusDecoder()
    damaged = frame()[:-1] + bytes([frame()[-1] ^ 1])
    assert decoder.feed(damaged + frame(8, 1001) + frame(9, active=2) + frame(10)) == [
        Status(10, 0, 0, True),
    ]
    assert decoder.crc_errors == 1
    assert decoder.invalid_frames == 2
