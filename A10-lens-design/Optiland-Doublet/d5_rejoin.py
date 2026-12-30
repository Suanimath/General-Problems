"""Preserve a still-live single CPU optical process if its launch terminal
was lost. Never attach to a GPUQ process, never restart a running command."""
import os,sys,time,signal,shutil
from pathlib import Path
import guard
def follow(tag,pid,stamp,job):
    assert job.startswith("d5_sag") and tag.startswith('d5_sag')
    pid=int(pid);d=Path('/proc')/str(pid)
    def alive():
        try:
            r=(d/'stat').read_text().split()
            return r[21]==stamp and r[2] not in ('Z','X') and (d/'cwd').resolve()==Path.cwd() and job.encode() in (d/'cmdline').read_bytes().split(b'\x00')
        except FileNotFoundError:return False
    if not alive():print('finished before reattachment',flush=True);return
    os.nice(12)
    def stop(*a):raise SystemExit('terminated')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    first=time.monotonic();c0=guard.cpu();low=0
    with open('runs/'+tag+'.csv','x')as f:
        print('s,cpu_C,cpu_pct,ram_GB,gpu_C,gpu_W,gpu_free_MiB,gpu_pct,paused,free_MiB',file=f)
        try:
            while alive():
                t=max(float(k.read_text())*.001 for k in guard.sensors)
                mem=int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))/1048576
                c1=guard.cpu();pc=100*(1.-(c1[1]-c0[1])/max(1,c1[0]-c0[0]));c0=c1
                disk=shutil.disk_usage('.').free/2**20
                tg,pw,fg,util=guard.gpu()
                idle=(d/'stat').read_text().split()[2]=='T' if alive() else False
                dt=time.monotonic()-first;low=low+1 if mem<3 else 0
                print(f'{dt:.2f},{t:.1f},{pc:.1f},{mem:.2f},{tg},{pw:.2f},{fg:.0f},{util},{int(idle)},{disk:.0f}',file=f,flush=True)
                if dt>22800 or mem<1.5 or low>=6 or disk<2048 or Path('STOP').exists() or Path('../STOP').exists():raise SystemExit('resource or time guard')
                if alive():
                    if not idle and (disk<2816 or t>=80 or pc>68 or mem<6.25):os.kill(pid,signal.SIGSTOP)
                    elif idle and disk>=2816 and t<=71 and pc<54 and mem>=7.5:os.kill(pid,signal.SIGCONT)
                time.sleep(.45)
        finally:
            if alive():
                os.kill(pid,signal.SIGTERM)
                if alive():os.kill(pid,signal.SIGCONT)
if __name__=='__main__':follow(*sys.argv[1:])
