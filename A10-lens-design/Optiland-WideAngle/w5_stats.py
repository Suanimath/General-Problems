"""Counter-only build of the design Jacobian, completely separate from the unmodified judge."""
import os,hashlib,ctypes as ct,subprocess,fcntl
from pathlib import Path
import optimize

def install():
    global meter
    src=Path('wave.cpp').read_text()
    old=src
    for needle,i in [('for(int j=0;j<count;j++){',0),('for(int attempt=0;attempt<13;attempt++){',1),
                     ('for(int i=0;i<16;i++){\n    double c=a[i]',2),('done=true;break;',3)]:
        assert src.count(needle)==1
        if i==2:src=src.replace(needle,needle.replace('{\n','{hist[2]++;\n'))
        elif i==3:src=src.replace(needle,'hist[3]++;'+needle)
        else:src=src.replace(needle,needle+'hist['+str(i)+']++;')
    src='static unsigned long long hist[4]={0,0,0,0};\n'+src+'\nextern "C" void snapshot(unsigned long long *q){for(int j=0;j<4;j++)q[j]=hist[j];}\n'
    digest=hashlib.sha256(src.encode()).hexdigest()[:16]
    path=Path('runs/w5_meter_'+digest+'.so')
    with path.with_suffix('.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix('.'+str(os.getpid())+'.so')
            subprocess.run(['g++','-x','c++','-std=c++17','-O3','-march=native','-shared','-fPIC','-','-o',str(tmp)],input=src.encode(),check=True)
            tmp.replace(path)
    meter=ct.CDLL(str(path))
    for proc in [meter.slope,meter.spectrum,meter.attenuation]:
        proc.argtypes=optimize.wave.slope.argtypes
    meter.snapshot.argtypes=[ct.POINTER(ct.c_ulonglong)]
    meter.snapshot.restype=None
    optimize.wave=meter
    return hashlib.sha256(old.encode()).hexdigest(),digest
def read():
    a=(4*ct.c_ulonglong)()
    meter.snapshot(a)
    return dict(zip(('rays_entered','aim_attempts','surface_attempts','rays_differentiated'),a))

