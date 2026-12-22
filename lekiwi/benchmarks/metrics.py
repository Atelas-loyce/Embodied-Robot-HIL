"""Compute episode metrics from raw cycle data. No simulator imports."""
import json
import re
from pathlib import Path
import numpy as np

PHASES='SEARCH PICK ALIGN GRASP CLEAR RETURN PLACE DROP WAIT'.split()


def series(path):
    rows=np.loadtxt(path/'steps.csv',delimiter=',',dtype=str,ndmin=2)
    w,s,x,y,a,hit,n,seen,done,retry,dt,seq=rows[:,[0,1,3,4,5,6,7,8,9,10,11,12]].astype(float).T
    return (w-w[0],s,rows[:,2],x,y,np.unwrap(a),hit,n,seen,done,retry,dt,seq,rows[:,13])


def metrics(path):
    m=json.loads((path/'meta.json').read_text())
    if not (path/'steps.csv').exists():
        return m
    w,s,phase,x,y,yaw,hit,n,seen,done,retry,dt,seq,after=series(path)
    dw=np.diff(w,append=w[-1]+np.median(np.diff(w)))
    ds=np.diff(s,prepend=0)
    dist=np.hypot(np.diff(x,prepend=x[0]),np.diff(y,prepend=y[0]))
    turn=np.abs(np.diff(yaw,append=yaw[-1]))
    v=dist/ds
    moving=v>.015
    spinning=(~moving)&(turn/ds>.1)
    wall=dw.sum()
    t=s[-1]
    for p in PHASES:
        m[p]=dw[phase==p].sum()
        m['sim_'+p]=ds[phase==p].sum()
    cells=np.floor(np.stack([x,y],axis=1)/.25).astype(int)
    cells=cells[np.r_[True,np.any(np.diff(cells,axis=0),axis=1)]]
    stationary=~(moving|spinning)
    idle=stationary & np.isin(phase,['SEARCH','PICK','RETURN','WAIT'])
    # Count new contacts after at least 0.2 simulated seconds without touching.
    hits=np.flatnonzero(hit)
    attempts=int(np.sum((after=='GRASP')&(phase!='GRASP')))
    lifts=int(np.sum((after=='CLEAR')&(phase=='GRASP')))
    # From failed action to the next pickup/return; overlaps task phases.
    recovering=False
    recovery=0.
    for i in range(len(phase)):
        if recovering:
            recovery+=dw[i]
            if after[i] in ('PICK','RETURN'):
                recovering=False
        if after[i]=='WAIT' or (after[i]=='SEARCH' and phase[i] not in ('SEARCH','DROP')):
            recovering=True
    m.update(wall=wall,sim=t,rtf=t/wall,control_hz=len(s)/wall,physics_ms=dt[0]*1000,
             rotation_deg=np.degrees(turn.sum()),distance=dist.sum(),mean_mps=dist.sum()/t,
             max_mps=v.max(),accel_rms=np.mean((np.diff(v)/ds[1:])**2)**.5,
             motion_s=dw[moving].sum(),spin_s=dw[spinning].sum(),idle_s=dw[idle].sum(),
             revisit_pct=100*(1-len(np.unique(cells,axis=0))/len(cells)),
             collisions=int(bool(len(hits)))+int(np.sum(np.diff(hits)>10)),
             tracks=int(n[-1]),excess_tracks=int(max(n[-1]-3,0)),observations=int(seen[-1]),
             repeat_hits=int(seen[-1]-n[-1]),attempts=attempts,lifts=lifts,
             verified=int(done[-1]),grasp_pct=100*lifts/attempts if attempts else None,
             per_cube_s=wall/done[-1] if done[-1] else None,
             recovery_s=recovery,retries=int(np.sum(np.diff(retry)>0)),
             startup_frame=dw[0],navigation=m['PICK']+m['RETURN'],
             step_overrun=np.maximum(dw[1:]-.020,0).sum())
    for file in ['detect','memory','render','ppo']:
        if (path/(file+'.csv')).exists():
            d=np.loadtxt(path/(file+'.csv'),delimiter=',',ndmin=2)[:,1]
            m.update({file+'_ms':d.mean()*1000,file+'_s':d.sum(),file+'_calls':len(d)})
    m['rgbd_fps']=m.get('render_calls',0)/wall
    ros=(path/'ros.log').read_text(errors='replace')
    start=None
    delays=[]
    for line in ros.splitlines():
        stamp=re.search(r'\[(\d+\.\d+)\]',line)
        if not stamp: continue
        if 'Begin navigating from' in line:
            start=float(stamp[1])
        if start and 'begin computing control effort' in line:
            delays.append(float(stamp[1])-start)
            start=None
    m['plan_to_control_s']=sum(delays)
    m['plan_to_control_n']=len(delays)
    m['progress_failures']=ros.count('Failed to make progress')
    m['frontier_cpu_s']=sum(map(float,re.findall(r'^FRONTIER_S ([\d.e+-]+)',ros,re.M)))
    m['plans']=len(re.findall('^PLAN ',ros,re.M))
    m['goals']=len(re.findall(r'lekiwi_frontier\]: (?:PICK|RETURN|frontier|survey):',ros))
    m['replans_est']=max(m['plans']-m['goals'],0)
    m['scans']=ros.count('lekiwi_frontier]: spin:')
    if (path/'resources.csv').stat().st_size:
        res=np.loadtxt(path/'resources.csv',delimiter=',',ndmin=2)
        for k,r in zip(('cpu_pct','ram_mib','gpu_pct','vram_mib'),res.T[1:]):
            if np.isfinite(r).any():
                m[k]=float(np.nanmean(r))
    return m


if __name__=='__main__':
    for path in Path('performance').glob('*/*/steps.csv'):
        m=metrics(path.parent)
        print(m['label'],m['seed'],m.get('status','running'),
              ' '.join(f'{k}={m[k]:.1f}' for k in ['wall','sim','verified','distance','spin_s','idle_s','collisions',*PHASES]))
