"""Use the board for PI; simulate the unloaded wheel on the host."""

import argparse
import csv
import json
from pathlib import Path
import struct
import time

import serial

from robot_hil_bridge.legacy_protocol import crc, HEADER, StatusDecoder
from robot_hil_bridge.motor import Motor, MotorParameters


def wheel_command(sequence, target, feedback):
    # The historical protocol is unitless. This bench defines 50 counts per rad/s.
    values = [round(target * 50), 0, round(feedback * 50), 0]
    if any(abs(value) > 1000 for value in values):
        raise ValueError('Wheel setpoint or feedback is outside the legacy wire range.')
    body = struct.pack('<BBBhhhh', sequence, 1, 8, *values)
    return HEADER + body + struct.pack('<H', crc(body))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('port')
    parser.add_argument('--motor-config', type=Path, required=True)
    parser.add_argument('--csv', type=Path, required=True)
    args = parser.parse_args()
    text = args.motor_config.read_text(encoding='utf-8')
    if args.motor_config.suffix.lower() == '.json':
        config = json.loads(text)
    else:
        import yaml
        config = yaml.safe_load(text)
    parameters = MotorParameters(**config)
    motor = Motor(parameters)
    period = .04
    duration = 18.0
    decoder = StatusDecoder()
    with serial.Serial(args.port, 115200, timeout=.002, write_timeout=.10) as port:
        port.reset_input_buffer()
        with args.csv.open('x', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(['host_s', 'target_rad_s', 'speed_rad_s', 'error_rad_s',
                             'pwm_duty', 'current_a', 'voltage_v', 'torque_nm', 'feedback_age_s'])
            speed = duty = 0.0
            sample = motor.step(0, 0, .001, enabled=False)
            start = last = next_send = next_sample = time.monotonic()
            last_valid = None
            pending = {}
            sent = 0
            while True:
                now = time.monotonic()
                elapsed = now - start
                if elapsed >= duration:
                    break
                target = 0.0 if elapsed < 2 or elapsed >= 12 else (2.0 if elapsed < 7 else 4.0)
                age = now - last_valid if last_valid is not None else float('inf')
                enabled = age < .10 and now - last < .10
                remaining = min(now - last, .10)
                last = now
                # Only the independent bench has its own inertia and drag.
                while remaining > 0:
                    dt = min(remaining, .002)
                    sample = motor.step(duty, speed, dt, enabled)
                    speed += (sample.wheel_torque - .025 * speed) / .030 * dt
                    remaining -= dt
                if now >= next_send:
                    sequence = sent % 256
                    pending[sequence] = now
                    pending = {seq: stamp for seq, stamp in pending.items()
                               if now - stamp < .10}
                    packet = wheel_command(sequence, target, speed)
                    if port.write(packet) != len(packet):
                        raise RuntimeError('Incomplete serial write.')
                    sent += 1
                    next_send += (int((now - next_send) / period) + 1) * period
                if now >= next_sample:
                    state = sample
                    writer.writerow([elapsed, target, speed, target-speed, state.duty,
                                     state.current, state.voltage, state.wheel_torque, age])
                    next_sample = now + .01
                for reply in decoder.feed(port.read(port.in_waiting or 1)):
                    when = pending.pop(reply.sequence, None)
                    received = time.monotonic()
                    if when is not None and received - when < .10 and reply.active:
                        duty = reply.pwm_left / 1000
                        last_valid = received
            if last_valid is None:
                raise RuntimeError('No fresh control response from the STM32.')
            if abs(speed) > .15:
                raise RuntimeError(f'Wheel had not stopped within the bench tolerance: {speed:.3f} rad/s')
    print(f'Bench complete: final speed {speed:.4f} rad/s; CRC errors {decoder.crc_errors}.')


if __name__ == '__main__':
    main()
