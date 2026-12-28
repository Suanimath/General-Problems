import os,sys,time,signal,subprocess,pathlib,shutil
from pathlib import Path
def cool():
 t=max(float(f.read_text())/1000 for f in Path('/sys/class/hwmon').glob('*/temp1_input'))
 ram=int(next(r.split()[1]for r in Path('/proc/meminfo').read_text().splitlines()if r.startswith('MemAvailable')))/1048576
 return t,ram
def supervise():
 t0=time.monotonic();p=None;paused=False
 with open(sys.argv[1]+'.usage','a')as log:
  try:
   while p is None or p.poll() is None:
    t,r=cool()
    temp,power,free=map(float,subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,power.draw,memory.free','--format=csv,noheader,nounits']).split(b','))
    print(round(time.monotonic()-t0,2),t,round(r,2),temp,power,free,paused,file=log,flush=True)
    if time.monotonic()-t0>900 or r<3 or temp>=80 or free<4096 or shutil.disk_usage('.').free<3*2**30 or Path('STOP').exists():raise RuntimeError('guard')
    if t>=85 or temp>=77 or r<5 or power>=195:
     if p and not paused:os.killpg(p.pid,signal.SIGSTOP);paused=True
    elif t<=79 and temp<=73 and r>6 and power<185:
     if p is None:p=subprocess.Popen([sys.executable,*sys.argv[2:]],start_new_session=True)
     elif paused:os.killpg(p.pid,signal.SIGCONT);paused=False
    time.sleep(1)
   sys.exit(p.returncode)
  finally:
   if p and p.poll() is None:
    os.killpg(p.pid,signal.SIGCONT);os.killpg(p.pid,signal.SIGTERM);p.wait()
if __name__=='__main__':supervise()
