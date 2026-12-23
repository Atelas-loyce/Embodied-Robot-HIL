"""Headless regression: real patrol physics and software PID, no serial or ROS."""
import numpy as np
import mujoco as mj
from .chassis_bench import CASES, WHEELS, ARM_JOINTS, ARM_HOME, load_patrol_model
from .base_controller import SoftwarePIDWheelController
from .patrol_drive import PatrolDrive, DT


def main():
    m = load_patrol_model()
    aids = [m.actuator('base_'+x+'_wheel').id for x in WHEELS]
    w = m.jnt_dofadr[m.actuator_trnid[aids,0]]
    for key, cmd in CASES.items():
        d = mj.MjData(m)
        d.qpos[:7] = [0,0,-.065,1,0,0,0]
        for j,v in zip((*ARM_JOINTS,'Jaw'), (*ARM_HOME,.8)):
            d.joint(j).qpos[0] = v
            d.ctrl[m.actuator(j).id] = v
        drive = PatrolDrive(m,d,SoftwarePIDWheelController())
        rows = []
        for i in range(200):
            u = drive.compute(cmd if i>=50 else (0,0,0),d.qvel[w],'nav')
            d.ctrl[aids] = u
            mj.mj_step(m,d,nstep=drive.substeps)
            if i>=100:
                a,b,c,e = d.qpos[3:7]
                yaw = np.arctan2(2*(a*e+b*c),1-2*(c*c+e*e))
                C,S = np.cos(yaw),np.sin(yaw)
                x,y = d.qvel[:2]
                rows.append([C*x+S*y,C*y-S*x,d.qvel[5]])
        mean = np.mean(rows,axis=0)
        error = max(abs(mean[j]/v-1) for j,v in enumerate(cmd) if v)
        print(key,mean.round(5),f'{error:.2%}')
        assert error < .05 and abs(d.time-4)<1e-7
        assert not drive.compute((0,0,0),d.qvel[w],'nav').any()
        assert not drive.compute(cmd,d.qvel[w],'stop').any()
        ref = SoftwarePIDWheelController()
        assert np.allclose(drive.compute(cmd,d.qvel[w],'ppo'),ref.compute(*cmd,d.qvel[w],DT))
    print('PASS')


if __name__ == '__main__':
    main()

