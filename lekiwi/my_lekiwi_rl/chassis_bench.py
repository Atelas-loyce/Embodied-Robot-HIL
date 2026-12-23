"""Offline LeKiwi chassis bench. Never opens a serial port or starts ROS."""
import numpy as np
import mujoco as mj
from .lekiwi_patrol_sim import load_patrol_model
from .env import ARM_HOME, ARM_JOINTS
from .base_controller import SoftwarePIDWheelController

from .patrol_drive import WheelGeometry, CosineRamp, DT, WHEELS


def run(m, cmd, mode, duration=3., ramp=.32):
    d = mj.MjData(m)
    d.qpos[:7] = [0,0,-.065,1,0,0,0]
    for j,v in zip((*ARM_JOINTS,'Jaw'), (*ARM_HOME,.8)):
        d.joint(j).qpos[0] = v
        d.ctrl[m.actuator(j).id] = v
    aids = [m.actuator('base_'+x+'_wheel').id for x in WHEELS]
    w = m.jnt_dofadr[m.actuator_trnid[aids,0]]
    pid = SoftwarePIDWheelController()
    if mode!='legacy':
        pid.kin=WheelGeometry(m,d)
    n = round(DT/m.opt.timestep)
    assert abs(n*m.opt.timestep-DT)<1e-8
    smoother = CosineRamp(ramp)
    rows = []
    for i in range(round((duration+2)/DT)):
        t = i*DT-1
        target = np.array(cmd,dtype=float) if 0<=t<duration else np.zeros(3)
        ref = target.copy()
        if mode in ('smooth','contact','fine'):
            ref = smoother.step(target)
        assert np.max(abs(pid.kin.body_vel_to_wheels(*ref)))<=6, 'Wheel saturation'
        d.ctrl[aids] = pid.compute(*ref,d.qvel[w],DT)
        for _ in range(n):
            mj.mj_step(m,d)
            a,b,c,e = d.qpos[3:7]
            yaw = np.arctan2(2*(a*e+b*c),1-2*(c*c+e*e))
            C,S = np.cos(yaw),np.sin(yaw)
            u,v = d.qvel[:2]
            rows.append([d.time-1,*target,C*u+S*v,C*v-S*u,d.qvel[5],*d.qvel[3:5],
                         *d.qpos[:3],yaw,*d.qvel[w],*d.ctrl[aids],*d.qpos[3:7]])
    return np.array(rows)

from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT=Path(__file__).resolve().parent/'bench_results'
MODES=['legacy','geometry','smooth','fine','contact']
CASES={'forward':(.25,0,0),'reverse':(-.25,0,0),'left':(0,.20,0),
       'right':(0,-.20,0),'spin':(0,0,.8),'diagonal':(.14,.12,0),
       'arc':(.18,0,.55),'slow':(.10,0,0)}
LABELS=['原控制器','修正运动学','再加平滑起停','细步长 0.5 ms','低摩擦对照']
COLORS=['#9a5b35','#5669bc','#008483','#be3472','#879297']


def metrics(z,cmd):
    t=z[:,0]
    q=z[(t>=1)&(t<3)]
    mean=q[:,4:7].mean(0)
    err=abs(mean-np.array(cmd))
    pct=max(err[i]/abs(v) for i,v in enumerate(cmd) if v)*100
    def rms(a):
        return np.sqrt(np.mean(np.sum(a*a,axis=1)))
    move=z[(t>=0)&(t<3.8)]
    rest=z[t>=3.8]
    assert np.isfinite(z).all()
    return [*mean,pct,rms(q[:,7:9]),rms(move[:,7:9]),np.ptp(q[:,11])*1000,
            np.max(np.linalg.norm(rest[:,4:6],axis=1)),np.max(abs(rest[:,6]))]


def plot(data):
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus']=False
    fig,axs=plt.subplots(2,2,figsize=(14,8))
    fig.subplots_adjust(top=.80,bottom=.115,left=.085,right=.97,hspace=.42,wspace=.21)
    fig.text(.065,.925,'LeKiwi   /   底盘速度响应与振动',fontsize=20,weight='bold',color='#16304a')
    fig.text(.066,.873,'MuJoCo 软件在环     |     控制 50 Hz     |     物理采样 500 / 2000 Hz     |     0 s 启动，3 s 发出停车指令',fontsize=11)
    for ax,key,col,title in zip(axs.flat,['forward','left','spin','forward'],[4,5,6,8],
            ['直行速度  (m/s)','横移速度  (m/s)','原地旋转角速度  (rad/s)','直行时俯仰角速度  (rad/s)']):
        for i,mode in enumerate(MODES):
            z=data[key,mode]
            ax.plot(z[:,0],z[:,col],color=COLORS[i],lw=1.45 if col<8 else .75,label=LABELS[i],zorder=4 if mode=='fine' else 2)
        if col<8:
            ax.plot(z[:,0],z[:,col-3],'--',color='#1c2933',lw=1.25,label='指令',zorder=5)
        ax.set(xlim=(-.2,3.9),xlabel='仿真时间 (s)')
        ax.set_title(title,loc='left',fontsize=12)
        ax.grid(alpha=.2)
        ax.spines[['right','top']].set_visible(False)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.98,.963),ncol=3,frameon=False)
    fig.text(.065,.025,'最后一组为接触模型敏感性实验，未做实物标定。各曲线均为原始采样。',color='#43546a')
    fig.savefig(OUT/'response.png',dpi=140)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    m=load_patrol_model()
    pairs=[m.pair('omniwheel_'+x).id for x in WHEELS]
    data={}
    with (OUT/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow('case mode vx vy wz max_axis_error_pct steady_tilt_rate_rms motion_tilt_rate_rms height_pp_mm stop_speed stop_wz'.split())
        for mode in MODES:
            m.opt.timestep=.0005 if mode=='fine' else .002
            if mode=='contact':
                m.pair_friction[pairs,0]=.015
            for key,cmd in CASES.items():
                z=run(m,cmd,mode)
                data[key,mode]=z
                np.savetxt(OUT/f'{key}_{mode}.csv',z,fmt='%.9g',delimiter=',',comments='',
                    header='t,cmd_vx,cmd_vy,cmd_wz,vx,vy,wz,roll_rate,pitch_rate,x,y,z,yaw,left,right,rear,u_left,u_right,u_rear,qw,qx,qy,qz')
                stats=metrics(z,cmd)
                writer.writerow([key,mode,*stats])
                if mode=='fine': print(mode,key,np.round(stats,5))
    plot(data)


if __name__=='__main__':
    main()

