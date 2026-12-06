"""Validate the two legacy PWM channels on a real board without actuators."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import struct
import time

import serial

from robot_hil_bridge.legacy_protocol import crc, HEADER, StatusDecoder


PERIOD = .04
LEASE = .10


def command(sequence, target, feedback):
    values = (*target, *feedback)
    if any(not math.isfinite(v) or abs(v) > 1 for v in values):
        raise ValueError('This isolated bench limits target and feedback to 1 rad/s.')
    payload = struct.pack('<hhhh', *(round(v * 50) for v in values))
    body = bytes((sequence, 1, len(payload))) + payload
    return HEADER + body + struct.pack('<H', crc(body))


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


class Bench:
    def __init__(self, port, writer):
        self.port = port
        self.writer = writer
        self.decoder = StatusDecoder()
        self.pending = {}
        self.samples = {}
        self.rtts = []
        self.stamps = []
        self.sent = self.matched = self.unmatched = 0
        self.origin = time.monotonic()
        self.last_write = None

    def send(self, label, target, feedback):
        now = time.monotonic()
        seq = self.sent % 256
        packet = command(seq, target, feedback)
        require(self.port.write(packet) == len(packet), 'Incomplete COM5 write.')
        self.pending[seq] = (now, label, target, feedback)
        self.last_write = now
        self.sent += 1

    def receive(self, phase):
        now = time.monotonic()
        frames = self.decoder.feed(self.port.read(self.port.in_waiting or 1))
        now = time.monotonic()
        for frame in frames:
            self.stamps.append(now)
            tx = self.pending.pop(frame.sequence, None)
            rtt = (now - tx[0]) * 1000 if tx and now - tx[0] < LEASE else None
            self.writer.writerow([
                now-self.origin, phase, frame.sequence, frame.pwm_left,
                frame.pwm_right, int(frame.active), rtt, tx[1] if rtt is not None else None,
                *(tx[2]+tx[3] if rtt is not None else [None]*4),
            ])
            if rtt is None:
                self.unmatched += 1
                continue
            self.matched += 1
            self.rtts.append(rtt)
            self.samples.setdefault(tx[1], []).append(frame)
        self.pending = {seq: tx for seq, tx in self.pending.items() if now-tx[0] < LEASE}
        require(self.decoder.crc_errors == self.decoder.invalid_frames == 0,
                'CRC or protocol mismatch observed; stopped before the next stimulus.')
        return now, frames

    def hold(self, label, target, feedback=(0., 0.), seconds=.48):
        start = next_send = time.monotonic()
        end = start + seconds
        while time.monotonic() < end:
            now = time.monotonic()
            if now >= next_send:
                self.send(label, target, feedback)
                next_send += (int((now-next_send)/PERIOD) + 1)*PERIOD
            self.receive(label)
        data = self.samples.get(label, [])
        require(len(data) >= 5 and all(f.active for f in data),
                f'{label}: insufficient active, matched replies.')
        return data

    def timeout(self, label):
        deadline = time.monotonic()+.30
        elapsed = None
        while time.monotonic() < deadline:
            now, frames = self.receive(label)
            for f in frames:
                if not f.active:
                    require(f.pwm_left == f.pwm_right == 0, f'{label}: residual PWM.')
                    if elapsed is None:
                        elapsed = now - self.last_write
        require(elapsed is not None and elapsed < .18, f'{label}: no timely inactive zero.')
        return elapsed

    def stats(self):
        values = sorted(self.rtts)
        return {
            'sent': self.sent, 'matched': self.matched, 'lost': self.sent-self.matched,
            'crc_errors': self.decoder.crc_errors,
            'invalid_frames': self.decoder.invalid_frames,
            'unmatched_including_repeated_status': self.unmatched,
            'rtt_mean_ms': statistics.mean(values),
            'rtt_p95_ms': values[math.ceil(.95*len(values))-1],
            'rtt_max_ms': max(values),
            'median_host_status_interval_ms': 1000*statistics.median(
                b-a for a,b in zip(self.stamps,self.stamps[1:])),
        }


def median_pwm(samples, index):
    field = ('pwm_left', 'pwm_right')[index]
    return statistics.median(getattr(x, field) for x in samples[-5:])


def test_pair(bench, label, target, changed, both):
    drive = bench.hold(label+'_drive',target)
    matched = bench.hold(label+'_matched_feedback',target,target,.34)
    feedback = list(target)
    feedback[changed] += .25
    changed_samples = bench.hold(label+'_perturbed_feedback',target,tuple(feedback),.34)
    before = [median_pwm(matched,i) for i in range(2)]
    after = [median_pwm(changed_samples,i) for i in range(2)]
    activated = [median_pwm(drive,i) for i in range(2)]
    other = 1-changed
    require(activated[changed] > 15, f'{label}: selected wheel did not respond.')
    require(both or all(abs(getattr(f, ('pwm_left','pwm_right')[other])) <= 3
                for f in drive+matched+changed_samples),
            f'{label}: idle channel produced PWM.')
    require(not both or activated[other] > 15, f'{label}: second wheel did not respond.')
    require(before[changed] > 5, f'{label}: no retained integral with matched feedback.')
    require(before[changed]-after[changed] > 12, f'{label}: feedback did not change selected PWM.')
    require(abs(before[other]-after[other]) <= 4, f'{label}: cross-channel PWM change.')
    return {'target':target,'initial_pwm':activated,'matched_feedback_pwm':before,
            'perturbed_feedback':feedback,'perturbed_pwm':after}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',default='COM5')
    parser.add_argument('--csv',type=Path,required=True)
    args=parser.parse_args()
    with serial.Serial(args.port,115200,timeout=.002,write_timeout=.1) as port:
        port.reset_input_buffer()
        with args.csv.open('x',newline='',encoding='utf-8') as log:
            writer=csv.writer(log)
            writer.writerow(['receive_s','phase','seq','left_pwm','right_pwm','active',
                             'rtt_ms','matched_tx_phase','target_left','target_right',
                             'feedback_left','feedback_right'])
            bench=Bench(port,writer)
            result={}
            for f in bench.hold('zero_preflight',(0.,0.)):
                require(f.pwm_left == f.pwm_right == 0, 'Nonzero output on zero preflight.')
            bench.timeout('reset_before_A')
            for label,target,changed,both in [
                ('A',(.5,0.),0,False), ('B',(0.,.5),1,False),
                ('C',(.5,1.),0,True), ('D',(1.,.5),1,True),
            ]:
                result[label]=test_pair(bench,label,target,changed,both)
                print(json.dumps({label:result[label]}),flush=True)
                bench.timeout('reset_after_'+label)

            active=bench.hold('before_timeout',(.5,.5))
            require(min(active[-1].pwm_left,active[-1].pwm_right)>15,
                    'Both channels must be active before timeout test.')
            result['timeout_s']=bench.timeout('timeout_no_transmit')
            recovered=bench.hold('fresh_zero_after_timeout',(0.,0.))
            require(all(f.pwm_left==f.pwm_right==0 for f in recovered),
                    'Old output carried over after fresh zero command.')
            result['samples']=bench.stats()
            require(result['samples']['lost']/result['samples']['sent'] <= .05,
                    'More than 5 percent of probes had no matched response.')
            print('PASS',json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
