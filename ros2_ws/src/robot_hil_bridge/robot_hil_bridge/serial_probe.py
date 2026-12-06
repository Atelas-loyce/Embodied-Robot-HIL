"""Measure the historical zero-command STM32 link without enabling Gazebo effort."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import time

import serial

from robot_hil_bridge.legacy_protocol import probe_command, StatusDecoder


def run(port, duration, rate, response_timeout, csv_writer=None):
    decoder = StatusDecoder()
    pending = {}
    latencies = []
    sent = duplicates = late = nonzero = inactive = lost = 0
    last_matched = None
    period = 1 / rate
    start = time.monotonic()
    deadline = start + duration
    next_send = start

    while time.monotonic() < deadline or pending:
        now = time.monotonic()
        for sequence, sent_at in tuple(pending.items()):
            if now - sent_at >= response_timeout:
                del pending[sequence]
                lost += 1
        if now >= deadline and not pending:
            break
        if now < deadline and now >= next_send:
            sequence = sent % 256
            if sequence in pending:
                raise RuntimeError('Sequence reused before the prior request expired.')
            payload = probe_command(sequence)
            if port.write(payload) != len(payload):
                raise RuntimeError('Incomplete serial write.')
            pending[sequence] = now
            sent += 1
            next_send += (int((now - next_send) / period) + 1) * period
        for frame in decoder.feed(port.read(port.in_waiting or 1)):
            now = time.monotonic()
            sent_at = pending.pop(frame.sequence, None)
            if sent_at is None:
                if frame.sequence == last_matched:
                    duplicates += 1
                else:
                    late += 1
                continue
            delay = now - sent_at
            if delay >= response_timeout:
                late += 1
                lost += 1
                continue
            last_matched = frame.sequence
            latencies.append(delay * 1000)
            inactive += not frame.active
            nonzero += bool(frame.pwm_left or frame.pwm_right)
            if csv_writer is not None:
                csv_writer.writerow([
                    now - start, frame.sequence, delay * 1000,
                    frame.pwm_left, frame.pwm_right, int(frame.active),
                ])

    ordered = sorted(latencies)
    return {
        'sent': sent,
        'matched': len(ordered),
        'loss': lost,
        'loss_fraction': lost / sent if sent else None,
        'send_hz': sent / duration,
        'matched_hz': len(ordered) / (time.monotonic() - start),
        'duplicate_responses': duplicates,
        'unmatched_responses': late,
        'crc_errors': decoder.crc_errors,
        'invalid_frames': decoder.invalid_frames,
        'nonzero_matched_outputs': nonzero,
        'inactive_matched_outputs': inactive,
        'mean_rtt_ms': statistics.mean(ordered) if ordered else None,
        'p95_rtt_ms': ordered[math.ceil(len(ordered) * .95) - 1] if ordered else None,
        'max_rtt_ms': max(ordered, default=None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('port', help='Serial port, such as /dev/ttyUSB0 or COM3')
    parser.add_argument('--duration', type=float, default=10.0)
    parser.add_argument('--rate', type=float, default=50.0)
    parser.add_argument('--timeout', type=float, default=0.10)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    if not (0.1 <= args.duration <= 600 and 1 <= args.rate <= 100
            and 0.005 <= args.timeout < 256 / args.rate):
        parser.error('Invalid duration, rate or response timeout.')
    try:
        with serial.Serial(args.port, 115200, timeout=.002, write_timeout=.1) as port:
            port.reset_input_buffer()
            if args.csv is None:
                result = run(port, args.duration, args.rate, args.timeout)
            else:
                with args.csv.open('x', newline='', encoding='utf-8') as output:
                    writer = csv.writer(output)
                    writer.writerow(['host_elapsed_s', 'seq', 'rtt_ms',
                                     'pwm_left', 'pwm_right', 'active'])
                    result = run(port, args.duration, args.rate, args.timeout, writer)
    except (OSError, RuntimeError) as exc:
        parser.exit(2, f'Serial probe failed: {exc}\n')
    print(json.dumps(result, indent=2))
    return int(result['matched'] == 0 or result['nonzero_matched_outputs'] > 0)


if __name__ == '__main__':
    raise SystemExit(main())
