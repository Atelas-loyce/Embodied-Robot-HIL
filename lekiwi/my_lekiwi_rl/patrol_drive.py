"""Shared SIL/HIL chassis command shaping. No ROS, GUI or serial side effects."""
import numpy as np
import mujoco as mj

DT = .02
WHEELS = ('left', 'right', 'back')


class WheelGeometry:
    def __init__(self, model, data):
        mj.mj_forward(model, data)
        base = data.body('base_plate_layer_1_link')
        local = base.xmat.reshape(3, 3).T
        rows = []
        for name in WHEELS:
            g = 'wheel_' + name + '_collision'
            axis = data.xaxis[model.joint('base_' + name + '_wheel_joint').id]
            ax, ay, _ = local @ axis
            x, y, _ = local @ (data.geom(g).xpos - base.xpos)
            rows.append(np.array([ay, -ax, -(ax*x + ay*y)]) / model.geom(g).size[0])
        self.J = np.array(rows)

    def body_vel_to_wheels(self, vx, vy, wz):
        return self.J @ [vx, vy, wz]


class CosineRamp:
    """FIR with a raised-cosine step response, including changing inputs."""
    def __init__(self, seconds=.32):
        n = max(1, round(seconds/DT))
        self.weights = np.diff(.5-.5*np.cos(np.linspace(0, np.pi, n+1)))
        self.history = np.zeros((n, 3))

    def step(self, cmd):
        self.history[1:] = self.history[:-1].copy()
        self.history[0] = cmd
        return self.weights @ self.history


class PatrolDrive:
    def __init__(self, model, data, controller, legacy=False):
        self.controller = controller
        self.legacy = legacy
        self.original = controller.kin
        self.geometry = WheelGeometry(model, data)
        self.ramp = CosineRamp()
        self.source = None
        if not legacy:
            model.opt.timestep = .0005
        self.substeps = round(DT/model.opt.timestep)
        if abs(self.substeps*model.opt.timestep-DT) > 1e-8:
            raise ValueError('Physics timestep must divide control period')

    def compute(self, cmd, measured, source):
        ctrl = self.controller
        if self.legacy:
            return ctrl.compute(*cmd, measured, DT)
        if source != self.source:
            self.ramp.history.fill(0)
            if hasattr(ctrl, 'integral'):
                ctrl.integral.fill(0)
                ctrl.prev_err.fill(0)
            self.source = source
        if source == 'ppo':
            ctrl.kin = self.original
            return ctrl.compute(*cmd, measured, DT)
        ctrl.kin = self.geometry
        if source == 'stop' or (source == 'nav' and not np.any(cmd)):
            self.ramp.history.fill(0)
            if hasattr(ctrl, 'integral'):
                ctrl.integral.fill(0)
                ctrl.prev_err.fill(0)
            else:
                ctrl.compute(0., 0., 0., measured, DT)
            return np.zeros(3)
        ref = self.ramp.step(cmd)
        if source == 'nav':
            # Never exceed a newer speed limit or continue a reversed component.
            ref = np.clip(ref, np.minimum(cmd, 0.), np.maximum(cmd, 0.))
        peak = np.max(np.abs(self.geometry.body_vel_to_wheels(*ref)))
        ref *= ctrl.max_w / max(ctrl.max_w, peak)
        return ctrl.compute(*ref, measured, DT)

