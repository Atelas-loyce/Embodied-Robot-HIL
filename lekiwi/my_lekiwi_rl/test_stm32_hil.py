"""野火 STM32F103RCT6 (COM5 @ 115200) 三轮全向 PID 硬件在环独立台架测试脚本.

烧录完 lekiwi_hil.c 后，先运行本脚本 3 秒测通串口握手、PID 响应和往返延迟:
    .\luwu_mjlab\.venv\Scripts\python.exe -m my_lekiwi_rl.test_stm32_hil --port COM5
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from .base_controller import STM32SerialHILController


def main() -> None:
    parser = argparse.ArgumentParser(description="测试 STM32 COM5 三轮 PID HIL 串口闭环")
    parser.add_argument("--port", default="COM5", help="Windows 串口号 (默认 COM5)")
    parser.add_argument("--baud", type=int, default=115200, help="波特率 (默认 115200)")
    args = parser.parse_args()

    ctrl = STM32SerialHILController(port=args.port, baudrate=args.baud)
    meas = np.zeros(3, dtype=np.float64)
    try:
        print("开始发送 50 帧前进指令 (vx=0.25 m/s)，模拟一阶电机惯性闭环...")
        for step in range(1, 51):
            t0 = time.perf_counter()
            out = ctrl.compute(0.25, 0.0, 0.0, meas, 0.02)
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            # 简单一阶惯性模拟轮子加速过程
            meas = 0.7 * meas + 0.3 * out
            if step in (1, 5, 10, 25, 50):
                print(
                    f"  Frame {step:2d} | RTT={rtt_ms:5.2f}ms | "
                    f"STM32 PID 输出={np.round(out, 3)} | 模拟轮速={np.round(meas, 3)}"
                )
            time.sleep(0.02)
        print("台架测试结束！若上面 RTT < 10ms 且输出非零，即可带 --stm32 COM5 启动完整仿真！")
    finally:
        ctrl.close()


if __name__ == "__main__":
    main()
