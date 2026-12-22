"""LeKiwi 三轮全向底盘底层控制器抽象层 (SIL 软件在环 <-> STM32 HIL 硬件在环一键切换).

协议约定 (115200 8N1, ASCII 文本帧, 50Hz 闭环):
  - PC -> STM32: "W,<tL>,<tR>,<tB>,<fL>,<fR>,<fB>\n"
      tL/tR/tB: 三轮目标角速度 (rad/s)
      fL/fR/fB: MuJoCo 实时反馈的三轮角速度 (rad/s)
  - STM32 -> PC: "O,<uL>,<uR>,<uB>\n"
      uL/uR/uB: STM32 FreeRTOS MotorTask PID 计算出的三轮驱动控制量 (rad/s)
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np

from .env import OmniKinematics


class BaseWheelController(ABC):
    """底盘三轮速度闭环控制器统一接口."""

    @abstractmethod
    def compute(
        self,
        cmd_vx: float,
        cmd_vy: float,
        cmd_wz: float,
        measured_wheel_vels: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """输入期望车体速度 [vx, vy, wz] 与当前三轮反馈转速，返回三轮控制指令 [uL, uR, uB]."""

    def close(self) -> None:
        pass


class SoftwarePIDWheelController(BaseWheelController):
    """SIL 软件在环三轮速度 PID 控制器 (作为 STM32 接入前的基准对照)."""

    def __init__(self, kp: float = 1.0, ki: float = 0.25, kd: float = 0.02, max_w: float = 6.0):
        self.kin = OmniKinematics()
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_w = max_w
        self.integral = np.zeros(3, dtype=np.float64)
        self.prev_err = np.zeros(3, dtype=np.float64)

    def compute(
        self,
        cmd_vx: float,
        cmd_vy: float,
        cmd_wz: float,
        measured_wheel_vels: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        target_w = np.clip(self.kin.body_vel_to_wheels(cmd_vx, cmd_vy, cmd_wz), -self.max_w, self.max_w)
        err = target_w - measured_wheel_vels
        self.integral = np.clip(self.integral + err * dt, -2.0, 2.0)
        deriv = (err - self.prev_err) / max(dt, 1e-4)
        self.prev_err = err
        out = target_w + 0.35 * (self.kp * err + self.ki * self.integral + self.kd * deriv)
        return np.clip(out, -self.max_w, self.max_w)


class STM32SerialHILController(BaseWheelController):
    """HIL 硬件在环控制器: 通过 USB-UART (COM5 @ 115200) 连接你的野火 STM32F103RCT6."""

    def __init__(self, port: str = "COM5", baudrate: int = 115200, max_w: float = 6.0):
        import serial

        self.kin = OmniKinematics()
        self.max_w = max_w
        self.port = port
        self.ser = serial.Serial(port=port, baudrate=baudrate, timeout=0.02, write_timeout=0.02)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()

        self.last_out = np.zeros(3, dtype=np.float64)
        self.timeout_streak = 0
        self.ok_frames = 0
        self.rtt_ms_acc = 0.0
        self.last_stat_t = time.time()
        print(f"[STM32 HIL] 已打开硬件串口 {port} @ {baudrate} 8N1 (三轮全向 PID 硬件在环已激活!)")

    def compute(
        self,
        cmd_vx: float,
        cmd_vy: float,
        cmd_wz: float,
        measured_wheel_vels: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        target_w = np.clip(self.kin.body_vel_to_wheels(cmd_vx, cmd_vy, cmd_wz), -self.max_w, self.max_w)
        frame = (
            f"W,{target_w[0]:.3f},{target_w[1]:.3f},{target_w[2]:.3f},"
            f"{measured_wheel_vels[0]:.3f},{measured_wheel_vels[1]:.3f},{measured_wheel_vels[2]:.3f}\n"
        )
        t0 = time.perf_counter()
        try:
            self.ser.write(frame.encode("ascii"))
            line = self.ser.readline().decode("ascii", errors="ignore").strip()
        except Exception as exc:
            self.timeout_streak += 1
            if self.timeout_streak == 10:
                print(f"[STM32 HIL 警告] 串口读写异常 ({exc}) -> 触发安全停机!")
            return np.zeros(3, dtype=np.float64)

        if line.startswith("O,"):
            parts = line.split(",")
            if len(parts) == 4:
                try:
                    out = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
                    self.last_out = np.clip(out, -self.max_w, self.max_w)
                    self.timeout_streak = 0
                    self.ok_frames += 1
                    self.rtt_ms_acc += (time.perf_counter() - t0) * 1000.0
                    now = time.time()
                    if now - self.last_stat_t >= 5.0 and self.ok_frames > 0:
                        avg_rtt = self.rtt_ms_acc / self.ok_frames
                        print(f"[STM32 HIL 心跳] 串口闭环正常 | 平均往返延迟: {avg_rtt:.2f} ms | 帧数: {self.ok_frames}")
                        self.rtt_ms_acc = 0.0
                        self.ok_frames = 0
                        self.last_stat_t = now
                    return self.last_out
                except ValueError:
                    pass

        self.timeout_streak += 1
        if self.timeout_streak >= 10:
            if self.timeout_streak == 10:
                print("[STM32 HIL 看门狗] 连续 10 帧未收到 STM32 回复 -> 安全急停 [0, 0, 0]!")
            return np.zeros(3, dtype=np.float64)
        return self.last_out

    def close(self) -> None:
        try:
            self.ser.write(b"W,0.000,0.000,0.000,0.000,0.000,0.000\n")
            self.ser.close()
        except Exception:
            pass
