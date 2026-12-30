"""Secondary spectrum in actual rays. Search controls only, FP64 throughout.
A basis vector scaled by 2 contributes four times its energy.
"""
import d4_native as d4
from d4_native import *
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess,hashlib,os
@lru_cache(None)
def build():
    h=hashlib.sha256()
    for file in ['d5_colour.cpp','d5_colour.h','d4_native.cpp']:h.update(Path(file).read_bytes())
    dst=Path('runs/d5_colour_'+h.hexdigest()[:15]+'.so')
    if not dst.exists():
        tmp=dst.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-ffp-contract=off','-fno-fast-math','-fPIC','-shared','-O3','d5_colour.cpp','-o',str(tmp)],check=True)
        tmp.replace(dst)
    f=ct.CDLL(str(dst)).coloured
    p,j,d=ct.c_void_p,ct.c_int,ct.c_double
    f.argtypes=[p,p,p,j,j,d,d,p,p,j,p]
    return f

def chrom(x,i,s,n,m,factors,fixed=False,full=False,e=0.,amin=0.):
    p=nodes(n,m,full)
    z=np.ascontiguousarray(x,float);g=np.ascontiguousarray(G[i],float)
    w=np.ascontiguousarray(factors,float)
    assert w.shape==(4,) and g.shape==(2,3) and z.shape==(9,)
    y=np.empty(len(p)*18+d4.NC);info=np.zeros(26)
    k=build()(z.ctypes.data,g.ctypes.data,p.ctypes.data,len(p),int(s),e,amin,y.ctypes.data,info.ctypes.data,int(fixed),w.ctypes.data)
    if k!=1:raise ArithmeticError(k)
    return y[:-d4.NC],y[-d4.NC:],info

def budget(z,i,s,n,m,fixed=True,full=True):
    y,g,state=trace(z,i,s,n,m,fixed=fixed,full=full)
    u,v,_=chrom(z,i,s,n,m,np.ones(4),fixed,full)
    assert np.linalg.norm(u-y)<1.e-11 and np.linalg.norm(v-g)<1.e-11
    W=[chrom(z,i,s,n,m,t,fixed,full)[0]for t in 1-np.eye(4)]
    # Rows of D are the four removed contrasts, then the residual G.
    D=y-np.array(W)
    D=np.vstack([D,y-D.sum(0)])
    K=D@D.T*1200
    P=np.diag(K)
    err=float(np.max(np.abs(K-np.diag(P))))
    assert err<2.e-10*max(1.,P.sum()) and abs(P.sum()-1200*(y@y))<3.e-10*max(1.,P.sum())
    w=np.array([1.7,3.,.25,2.])
    A=chrom(z,i,s,n,m,w,fixed,full)[0]
    assert np.linalg.norm(A-np.r_[w,1.]@D)<2.e-10*(1+np.linalg.norm(y))
    return dict(score=y@y,slack=min(g),G=P[4],C=P[:4].sum(),energies=P.tolist(),orth_error=err,
            primary=P[0]+P[2],secondary=P[1]+P[3],A=state[16],focus_shift=state[21])
def test(tag='d5_colourTest'):
    probes=json.loads(Path('runs/d5_bphSplit.json').read_text())
    records=[]
    for j,key in enumerate(['r3fit90172','r3fit9082','d5_bestApex','d5_bphUpper']):
        z,i,s=load(key)
        for k,n in enumerate([16,32]):
            row=budget(z,i,s,n,n*4)
            if j<3:
                test=probes[2*j+k];assert n==test['n']
                assert np.max(np.abs(np.array(row['energies'])-np.r_[test['sums'],test['G']]))<2.e-8
            row.update(key=key,n=n);records.append(row)
            print(key,n,row['energies'],row['score'],flush=True)
    cases=0
    for key in ['d5_bphUpper','d5_bestApex']:
        z,i,s=load(key)
        for slot in [0,1,2,3,4,10,11]:
            for f in (False,True):
                for fixed in (False,True):
                    a=budget(z,i,slot,5,13,fixed,f);cases+=1
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(heads=records,additional=cases),indent=2)+'\n')

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
