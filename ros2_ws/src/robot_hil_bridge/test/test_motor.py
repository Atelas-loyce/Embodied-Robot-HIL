from pathlib import Path
import math

import pytest
import yaml

from robot_hil_bridge.motor import Motor, MotorParameters


def configured():
    path = Path(__file__).parents[1] / 'config' / 'virtual_motor.yaml'
    return Motor(MotorParameters(**yaml.safe_load(path.read_text())))


def test_locked_rotor_analytical_response():
    m = configured()
    result = m.step(.1, 0, .003)
    p = m.parameters
    expected = 1.2 / p.resistance * (1 - math.exp(-p.resistance * .003 / p.inductance))
    assert result.current == pytest.approx(expected)
    assert result.wheel_torque == pytest.approx(
        p.torque_constant * expected * p.gear_ratio * p.efficiency)


def test_voltage_torque_current_and_direction():
    m = configured()
    p = m.parameters
    for sign in (1, -1):
        state = m.step(sign * 2, 0, 1)
        assert state.duty == sign
        assert state.current == sign * p.current_limit
        assert state.wheel_torque == sign * p.wheel_torque_limit


def test_back_emf_and_safety_reset():
    m = configured()
    sample = m.step(0, 3, 1)
    assert sample.motor_speed == 24
    assert sample.wheel_torque < 0
    assert m.step(.7, 3, .01, enabled=False).wheel_torque == 0
    assert m.current == 0
    m.step(1, 0, .01)
    with pytest.raises(ValueError):
        m.step(float('nan'), 0, .01)
    assert m.current == 0
