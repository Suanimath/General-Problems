"""Same Cartesian verification, continuation for ray aiming near tight blanks.
No ray may be dropped. Every step retains the signed travel checks. The
final launch is re-traced through all the faces on the full physical pupil.
"""
import f4_verify as fv
from pathlib import Path
import ctypes as ct,subprocess,sys,os,hashlib

def build():
    s=Path('physical_check.cpp').read_text()
    search='   double x=a/A,y=(b-B*h)/A;'
    assert s.count(search)==1
    s=s.replace(search,'   double x=.72*a/A,y=(.72*b-B*h)/A;')
    s=s.replace('   for(int step=0;step<9;step++){','   for(double scale: {.72,.91,1.}){ for(int step=0;step<12;step++){')
    s=s.replace('double rx=a-s0.x,ry=b-s0.y;','double rx=scale*a-s0.x,ry=scale*b-s0.y;')
    s=s.replace('if(!(err<1.e-9))return 4;','if(!(err<1.e-9))return 4; }')
    assert 'if(j>0 && travel < -1.e-9)return false;' in s
    print('continuation sha256',hashlib.sha256(s.encode()).hexdigest(),flush=True)
    path=Path('runs/p4grid'+str(os.getpid())+'.so')
    subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-fno-math-errno','-x','c++','-','-o',str(path)],input=s.encode(),check=True)
    lib=ct.CDLL(str(path));path.unlink()
    lib.shoot.argtypes=[ct.c_int]*3+[ct.c_double]*2+[ct.c_void_p]*3
    fv.pc.build=lambda:lib
    return lib

if __name__=='__main__':
    build()
    fv.verify(sys.argv[1])

