"""Averaged DC motor model driven by duty cycle and measured wheel velocity."""

from dataclasses import dataclass, fields
import math


def clamp(value, bound):
    return max(-bound, min(bound, value))


@dataclass(frozen=True)
class MotorParameters:
    bus_voltage: float
    resistance: float
    inductance: float
    back_emf: float
    torque_constant: float
    gear_ratio: float
    efficiency: float
    current_limit: float
    wheel_torque_limit: float

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in
               (getattr(self, field.name) for field in fields(self))):
            raise ValueError('Motor parameters must be finite and positive.')
        if self.efficiency > 1:
            raise ValueError('Efficiency must not exceed 1.')


@dataclass(frozen=True)
class MotorSample:
    duty: float
    voltage: float
    current: float
    motor_speed: float
    wheel_torque: float


class Motor:
    def __init__(self, parameters):
        self.parameters = parameters
        self.current = 0.0

    def step(self, duty, wheel_speed, dt, enabled=True):
        p = self.parameters
        if not all(math.isfinite(v) for v in (duty, wheel_speed, dt)) or dt <= 0:
            self.current = 0.0
            raise ValueError('Duty, wheel speed and positive dt must be finite.')
        motor_speed = p.gear_ratio * wheel_speed
        if not enabled:
            self.current = 0.0
            return MotorSample(0.0, 0.0, 0.0, motor_speed, 0.0)
        duty = clamp(duty, 1.0)
        voltage = duty * p.bus_voltage
        equilibrium = (voltage - p.back_emf * motor_speed) / p.resistance
        # Exact zero-order-hold integration of the electrical state.
        weight = -math.expm1(-p.resistance * dt / p.inductance)
        self.current = clamp(
            (1 - weight) * self.current + weight * equilibrium, p.current_limit)
        torque = p.torque_constant * self.current * p.gear_ratio * p.efficiency
        return MotorSample(duty, voltage, self.current, motor_speed,
                           clamp(torque, p.wheel_torque_limit))
