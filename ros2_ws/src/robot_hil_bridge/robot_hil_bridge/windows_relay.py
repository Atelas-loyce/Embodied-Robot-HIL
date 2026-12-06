"""Forward a single local TCP connection to the exclusively opened Windows COM port."""

import argparse
import socket

import serial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--com', default='COM5')
    parser.add_argument('--port', type=int, default=18765)
    args = parser.parse_args()
    try:
        with serial.Serial(args.com, baudrate=115200, timeout=.002,
                           write_timeout=.050) as uart:
            uart.reset_input_buffer()
            with socket.create_connection(('127.0.0.1', args.port), timeout=5) as peer:
                peer.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                peer.settimeout(.002)
                print(f'{args.com} connected to the WSL relay listener.', flush=True)
                while True:
                    try:
                        data = peer.recv(256)
                    except socket.timeout:
                        data = None
                    if data == b'':
                        return 0
                    if data and uart.write(data) != len(data):
                        raise OSError('Incomplete serial write')
                    reply = uart.read(uart.in_waiting or 1)
                    if reply:
                        peer.settimeout(.050)
                        peer.sendall(reply)
                        peer.settimeout(.002)
    except (OSError, serial.SerialException) as exc:
        parser.exit(1, f'COM relay stopped: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
