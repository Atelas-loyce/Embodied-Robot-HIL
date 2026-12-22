"""python -m benchmarks.compare_results [optimized label]"""
from pathlib import Path
import json, csv, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .metrics import metrics, series, PHASES

out=Path('reports')
out.mkdir(exist_ok=True)
labels=['baseline',sys.argv[1] if len(sys.argv)>1 else 'optimized']
paths={k:{int(p.parent.name):p.parent for p in Path('performance',k).glob('*/meta.json')}
       for k in labels}
results={k:{i:metrics(p) for i,p in ps.items()} for k,ps in paths.items()}
rows=[v for r in results.values() for v in r.values()]
with (out/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
    writer.writeheader()
    writer.writerows(rows)
a,b=(results[k] for k in labels)
seeds=sorted(set(a)|set(b))
passed=lambda m:m.get('status')=='pass'
paired=[s for s in seeds if passed(a.get(s,{})) and passed(b.get(s,{}))]
table=['# 三房间配对结果','', '按同种子比较，每轮需实际回收 3 件。未完成的耗时仅表示观察窗口。','',
       '|种子|基线状态|秒|件数|候选状态|秒|件数|','|---|---|---:|---:|---|---:|---:|']
for seed in seeds:
    line=[str(seed)]
    for group in (a,b):
        m=group.get(seed,{})
        line += [m.get('status','—'),str(round(m['wall'],1)) if 'wall' in m else '—',str(m.get('verified','—'))]
    table.append('|'+'|'.join(line)+'|')
table+=['','## 所有已结束轮次','']
for k in labels:
    finished=[m for m in results[k].values() if 'status' in m]
    total=lambda key:sum(m.get(key,0) for m in finished)
    table.append(f"- {k} 完成 {sum(map(passed,finished))}/{len(finished)}，举起 {total('lifts')}/{total('attempts')}，接触事件 {total('collisions')}，回收 {total('verified')} 件。")
table+=['',f'## 双方均成功的配对均值（{len(paired)} 对）','',
        '|指标|基线|候选|相对变化|','|---|---:|---:|---:|']
def mean(group,k):
    values=[group[i][k] for i in paired if group[i].get(k) is not None]
    return np.mean(values) if values else np.nan

for k in ['wall','sim','process_s','rtf',*PHASES,'navigation','idle_s','recovery_s','motion_s',
          'spin_s','distance','rotation_deg','accel_rms','revisit_pct','mean_mps','max_mps','grasp_pct',
          'collisions','per_cube_s','observations','excess_tracks','repeat_hits','retries','plans',
          'replans_est','plan_to_control_s','progress_failures','frontier_cpu_s','startup_frame','control_hz','physics_ms','rgbd_fps','render_ms',
          'detect_ms','detect_s','memory_ms','ppo_ms','ppo_calls','cpu_pct','gpu_pct','ram_mib','vram_mib']:
    x,y=mean(a,k),mean(b,k)
    delta=f'{100*(y/x-1):+.1f}%' if x else '—'
    if np.isfinite(x+y):
        table.append(f'|{k}|{x:.3f}|{y:.3f}|{delta}|')
if paired:
    # Exact decomposition per pair, holding baseline RTF fixed in the first term.
    alg=np.mean([(a[i]['sim']-b[i]['sim'])/a[i]['rtf'] for i in paired])
    eng=mean(a,'wall')-mean(b,'wall')-alg
    table+=['',f'固定各自基线 RTF，仿真任务长度变化折合节省 {alg:.2f} s，RTF 变化另贡献 {eng:.2f} s。分解不证明因果。']
(out/'benchmark_results.md').write_text('\n'.join(table)+'\n',encoding='utf8')
print('\n'.join(table[:19]))
if not b or not a:
    sys.exit()
colors=['#246399','#da702a']
def save(name):
    plt.tight_layout()
    plt.savefig(out/(name+'.png'),dpi=145)
    plt.close()
plt.figure(figsize=(9,4))
for j,g in enumerate((a,b)):
    for idx,i in enumerate(seeds):
        if i not in g or 'wall' not in g[i]: continue
        m=g[i]
        plt.bar(idx+(j-.5)*.38,m['wall'],.36,color=colors[j],hatch=None if passed(m) else '///',
                label=labels[j] if not idx else None)
plt.xticks(range(len(seeds)),seeds)
plt.ylabel('Wall seconds')
plt.title('Episode duration by seed | hatched = incomplete')
plt.legend()
save('duration')
groups=paired or [s for s in seeds if 'wall' in a.get(s,{}) and 'wall' in b.get(s,{})]
if not groups: sys.exit()
plt.figure(figsize=(10,4))
for j,g in enumerate((a,b)):
    plt.bar(np.arange(len(PHASES))+(j-.5)*.38,[np.mean([g[i][p] for i in groups]) for p in PHASES],
            .36,color=colors[j],label=labels[j])
plt.xticks(range(len(PHASES)),PHASES)
plt.title('Mean stage seconds | '+('paired completions' if paired else 'censored runs'))
plt.legend()
save('stages')
fig,ax=plt.subplots(figsize=(11,1.8+.55*len(seeds)))
for j,k in enumerate(labels):
    for idx,i in enumerate(seeds):
        if 'wall' not in results[k].get(i,{}): continue
        w,s,p,*_=series(paths[k][i])
        bounds=np.r_[0,np.flatnonzero(p[1:]!=p[:-1])+1,len(w)]
        for lo,hi in zip(bounds,bounds[1:]):
            ax.barh(2*idx+j,w[hi-1]-w[lo]+.02,left=w[lo],color=plt.cm.tab10(PHASES.index(p[lo])))
ax.set_yticks(range(2*len(seeds)),[str(i)+' '+k for i in seeds for k in labels])
ax.set_xlabel('Wall seconds')
ax.legend(handles=[matplotlib.patches.Patch(color=plt.cm.tab10(j),label=p) for j,p in enumerate(PHASES)],
          ncol=5,loc='lower center',bbox_to_anchor=(.5,1))
save('timeline')
fig,axes=plt.subplots(len(groups),2,figsize=(9,3.3*len(groups)),squeeze=False)
for idx,i in enumerate(groups):
    for j,k in enumerate(labels):
        ax=axes[idx,j]
        w,s,p,x,y,*_=series(paths[k][i])
        ax.plot(x,y,lw=.9,color=colors[j])
        ax.scatter(x[-1],y[-1],c='k',marker='x')
        ax.set(xlim=(-1.85,4.65),ylim=(-2.46,2.46),title=f'{k} / {i}    odom (m)',aspect='equal')
        ax.grid(alpha=.2)
save('paths')
fig,axes=plt.subplots(2,2,figsize=(11,5))
for j,k in enumerate(labels):
    for i in groups:
        r=np.loadtxt(paths[k][i]/'resources.csv',delimiter=',',ndmin=2)
        for m,ax in enumerate(axes.flat):
            ax.plot(r[:,0]-r[0,0],r[:,m+1],color=colors[j],alpha=.55,lw=.8,label=k if i==groups[0] else None)
            ax.set_title(['Host CPU %','Host RAM MiB','GPU %','VRAM MiB'][m])
axes[0,0].legend()
fig.supxlabel('Seconds since first sample')
save('resources')
