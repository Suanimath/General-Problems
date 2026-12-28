"""Exhaustive fixed-branch linear response of all singles and pairs.
Selection is stratified by shape shift, contact loss, contact gain and
footprint changes. No prediction counts as a feasible design.
"""
import ctypes as ct,subprocess,time,sys,itertools
import numpy as np
from q4_core import G,names,catalogue,desc,save,read
from p4_joint import schur,ALL,S,Local
from pathlib import Path
from functools import lru_cache

def get(source='p4s'):
    p=dict(np.load('runs/'+source+'_schur.npz'))
    for k,v in p.items():
        if v.dtype.kind=='f':p[k]=v.astype(float)
    p['cfg']=read('models/'+str(p['key'])+'.json')
    p['I']=np.array([names.index(t) for t in p['cfg']['ids']])
    assert np.array_equal(G[p['I']].ravel(),p['x'][26:])
    p['slack']=p['z'][1:28,0]-p['limits']
    p['J']=p['z'][1:28,1:]
    return p

def fixed(p,shift):
    if not shift:return p['Z'],p['L'],p['R']
    h=p['H'].astype(np.longdouble)
    h[:25,:25]+=shift*np.eye(25)
    u=schur(h,p['A'].astype(np.longdouble))
    return tuple(a.astype(float) for a in u[:3])

@lru_cache(None)
def lib():
    f=Path('runs/p4_pair.so')
    if not f.exists()or f.stat().st_mtime<Path('p4_pair.cpp').stat().st_mtime:
        subprocess.run(['g++','-O3','-march=native','-ffp-contract=fast','-std=c++17','-shared','-fPIC','p4_pair.cpp','-o',str(f)],check=True)
    fn=ct.CDLL(str(f)).pairs
    fn.argtypes=[ct.c_int]*6+[ct.c_void_p]*6
    return fn

def margins(p,Z,L):
    z=p['z'];T=np.vstack((Z,np.eye(18)))
    other=np.setdiff1d(np.arange(27),p['active'])
    slacks=p['slack'][other];slopes=p['J'][other]@T
    # All endpoint contenders at the largest field (the original maximizer
    # is here). The switching QP will examine all 15 fields and both signs.
    rim=z[40:].reshape(90,12,44)
    rr=z[28:40]
    gaps=[]
    for j in range(12):
        if j==5:continue
        u=rr[j]-rim[-6:,j]
        gaps.extend(u[u[:,0]>1.e-11])
    for j in range(0,12,2):
        gaps.append(rr[j]-rr[j+1]if rr[j,0]>rr[j+1,0]else rr[j+1]-rr[j])
    g=np.stack(gaps)
    c=np.r_[np.zeros(29),p['mu'],slacks,g[:,0]]
    mat=np.vstack((Z,L,slopes,g[:,1:]@T))
    end_multiplier=29+len(p['mu'])
    assert len(c)==4+len(mat) and len(slacks)+len(p['mu'])==27
    return c,mat,(end_multiplier,end_multiplier+len(slacks))

def changes(p):
    ids=[];delta=[]
    for i,j in enumerate(p['I']):
        v=catalogue[np.any(G[catalogue]!=G[j],axis=1)]
        assert len(v)==1500
        ids.append(v);delta.append(G[v]-G[j])
    return np.array(ids),np.array(delta)
def diff(p,I):
    return (G[I]-G[p['I']]).reshape(-1,18)
def vecs(p,Z,L,R):
    ids,d=changes(p)
    c,T,sep=margins(p,Z,L)
    tables=[]
    for i in range(6):
        idx=slice(3*i,3*i+3)
        D=d[i]
        cost=(D@p['r'][idx])+.5*np.einsum('ij,ij->i',D@R[idx,idx],D)
        tables.append(np.ascontiguousarray(np.c_[cost,D,D@T[:,idx].T]))
    return ids,c,sep,tables
def probe(rows,b,c,m):
    shape=len(rows),len(b)
    f=np.empty(shape);s=np.empty(shape);k=np.empty(shape,np.uint8)
    lib()(*shape,len(c),*m,len(c),*[u.ctypes.data for u in (rows,b,c,f,s,k)])
    return f.ravel(),s.ravel(),k.ravel()


bins=np.array([.125,.25,.50,1.,2.,4.,8.,16.,40.])
def retain(f,risk,ev,K):
    groups=np.searchsorted(bins,risk).astype(np.int16)*8+ev
    counts=np.bincount(groups,minlength=(len(bins)+1)*8)
    q=np.argsort(groups,kind='stable')
    out=[]
    for k,w in enumerate(np.split(q,counts.cumsum()[:-1])):
        if not len(w):continue
        size=K if k<8*6 else max(5,K//2)
        if k<8*2:size=4*K
        if len(w)>size:w=w[np.argpartition(f[w],size-1)[:size]]
        out.extend(w)
    return np.array(out),counts.reshape(-1,8)

def pool(source,tag,size='32',shifts='0,0.0000002,0.000003'):
    p=get(source);t0=time.monotonic();K=int(size)
    summary=[];bags=[];I0=p['I'];ntried=0
    for l,shift in enumerate(map(float,shifts.split(','))):
        Z,L,R=fixed(p,shift)
        ids,c,sep,tables=vecs(p,Z,L,R)
        events=np.zeros((len(bins)+1,8),int)
        for i in range(6):
            rows=tables[i]
            f,r,e=probe(rows,np.zeros((1,len(c))),c,sep)
            a=np.tile(I0,(len(f),1));a[:,i]=ids[i]
            if l==0:bags.append(a)
            stats=dict(shift=shift,layers=[i+1],count=len(f),retained=len(f),min_fixed=float(f.min()),events=np.bincount(e,minlength=8).tolist(),
                min_risk=float(r.min()),fixed_negative=int(np.sum(f<0)),zero_event_negative=int(np.sum((f<0)&(e==0))))
            ntried+=len(f)
            events+=retain(f,r,e,K)[1];summary.append(stats)
        for i,j in itertools.combinations(range(6),2):
            a,b=tables[i].copy(),tables[j]
            a[:,1:4]=a[:,1:4]@R[3*i:3*i+3,3*j:3*j+3]
            f,r,e=probe(a,b,c,sep)
            idx,hist=retain(f,r,e,K)
            events+=hist
            z=np.tile(I0,(len(idx),1));z[:,i]=ids[i,idx//len(b)];z[:,j]=ids[j,idx%len(b)]
            dn=diff(p,z);u=dn@p['r']+.5*np.einsum('ij,ij->i',dn@R,dn)
            assert np.max(abs(u-f[idx]))<1.e-9 and np.max(abs(np.max(abs(dn@Z.T),axis=1)-r[idx]))<1.e-9
            bags.append(z)
            stats=dict(shift=shift,layers=[i+1,j+1],count=len(f),retained=len(z),min_fixed=float(f.min()),events=hist.sum(0).tolist(),
                      min_risk=float(r.min()),fixed_negative=int(np.sum(f<0)),zero_event_negative=int(np.sum((f<0)&(e==0))),
                      min_under_1=float(np.min(f[r<1.],initial=np.inf))if r.min()<1. else None)
            ntried+=len(f);summary.append(stats)
        print('pass',shift,ntried,'neg',sum(a['fixed_negative']for a in summary if a['shift']==shift),
              'clean_neg',sum(a['zero_event_negative']for a in summary if a['shift']==shift),
              'shapes',events.sum(1),'events',events.sum(0),'seconds',time.monotonic()-t0,flush=True)
    I=np.unique(np.vstack(bags),axis=0)
    assert len(np.where(np.sum(I!=I0,axis=1)==1)[0])==9000
    save('runs/'+tag+'.json',dict(source=source,iterations=ntried,bins=bins.tolist(),width=K,
        flag_bits=['lost active multiplier','new contact','footprint or larger face changed'],retained=len(I),
        stats=summary,scope='Catalogue enumeration is exhaustive for this fixed local quadratic only. Selection for nonlinear trials is heuristic.'))
    np.savez('models/'+tag+'.npz',I=I.astype(np.int32),source=source)
    print('unique',len(I),'seconds',time.monotonic()-t0)
if __name__=='__main__':pool(*sys.argv[1:])

