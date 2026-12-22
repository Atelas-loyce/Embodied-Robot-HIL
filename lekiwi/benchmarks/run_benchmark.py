"""Run from project root with -m benchmarks.run_benchmark LABEL [SEEDS...]"""
import os, sys, json, subprocess as sp, time, argparse, threading
from pathlib import Path
import psutil

def sample(path, stop):
    psutil.cpu_percent()
    with (path/'resources.csv').open('w') as f:
        while not stop.wait(2):
            try:
                gpu = sp.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used',
                    '--format=csv,noheader,nounits'],text=True,timeout=4,
                    creationflags=sp.CREATE_NO_WINDOW).splitlines()[0]
            except Exception:
                gpu='nan,nan'
            print(time.perf_counter(),psutil.cpu_percent(),psutil.virtual_memory().used/2**20,
                  gpu,sep=',',file=f,flush=True)

def run(label, seed, domain, timeout):
    path=Path('performance',label,str(seed)).resolve()
    path.mkdir(parents=True,exist_ok=False)
    port=16000+domain
    env=dict(os.environ,LEKIWI_TRACE=str(path),TEST_SECONDS=str(timeout),PYTHONUTF8='1')
    meta=dict(seed=seed,label=label,domain=domain,timeout=timeout,
              commit=sp.check_output(['git','rev-parse','HEAD'],text=True).strip())
    (path/'diff.txt').write_bytes(sp.check_output(['git','diff','HEAD','--','my_lekiwi_rl']))
    def save():
        (path/'meta.json').write_text(json.dumps(meta,indent=2))
    save()
    print('START',label,seed,time.ctime(),flush=True)
    stop=threading.Event()
    cmd=f"""source /opt/ros/jazzy/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID={domain} ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST LEKIWI_PORT={port} LEKIWI_NO_RVIZ=1 LEKIWI_MEASURE=1
out=performance/{label}/{seed}
bash start_explore.sh & pid=$!
trap "kill -TERM $pid 2>/dev/null; wait $pid" EXIT
for ((n=0;n<{timeout+100};n++)); do
  if [[ -e "$out/stop" ]] || ! kill -0 $pid 2>/dev/null; then break; fi
  if [[ ! -f "$out/ready" ]] && ss -ltn | grep -q :{port}; then touch "$out/ready"; fi
  sleep 1
done"""
    with (path/'ros.log').open('wb') as ros, (path/'sim.log').open('wb') as sim:
        proc=sp.Popen(['wsl.exe','-d','Ubuntu-24.04','--exec','bash','-lc',cmd],stdout=ros,stderr=sp.STDOUT)
        try:
            for _ in range(45):
                if (path/'ready').exists() or proc.poll() is not None: break
                time.sleep(1)
            if not (path/'ready').exists():
                meta.update(status='infra')
                return
            time.sleep(4)
            threading.Thread(target=sample,args=(path,stop),daemon=True).start()
            start=time.perf_counter()
            try:
                result=sp.run([sys.executable,'-u','-m','my_lekiwi_rl.check_collect',
                    '--survey-collect','--seed',str(seed),'--port',str(port)],
                    env=env,stdout=sim,stderr=sp.STDOUT,timeout=timeout+50)
                log=(path/'sim.log').read_text(encoding='utf8',errors='replace')
                status='pass' if result.returncode==0 and 'DONE target=None verified=3/3' in log else (
                    'timeout' if 'Timeout before' in log else 'error')
            except sp.TimeoutExpired:
                status='watchdog'
            meta.update(status=status,process_s=time.perf_counter()-start)
        finally:
            stop.set()
            (path/'stop').touch()
            save()
            print(meta,flush=True)
            proc.wait(timeout=40)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label',choices=['baseline','optimized','pilotA','pilotB','pilotC','final'])
    p.add_argument('seeds',nargs='*',type=int,default=[42,43,44,45,46])
    p.add_argument('--timeout',type=int,default=600)
    p.add_argument('--domain',type=int,default=75)
    a=p.parse_args()
    for i,seed in enumerate(a.seeds):
        run(a.label,seed,a.domain+i,a.timeout)
