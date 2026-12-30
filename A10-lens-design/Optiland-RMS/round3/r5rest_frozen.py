"""Siew-inspired two-stage controls. No gradients or geometry changes in phase 1."""
import numpy as np
from r5rest_trace import beam,qc
from r5rest_engine import State,End,clock
from r5rest_chart import S
from collections import defaultdict

def physical(x):
    A,B,C,D=1.,0.,0.,1.
    for i in range(12):
        p=x[i]*(S if not i%2 else -S)
        C-=p*A;D-=p*B
        if i==5:h=A
        if i<11:
            g=x[12+i]/(1.65 if not i%2 else 1.)
            A+=g*C;B+=g*D
    return A,C,h
class Fixed:
    def __init__(self,key,strict=True):
        x,I,d=qc.baseline(key)
        z,_=qc.unpack(x)
        self.x=x
        self.z=z
        self.I=np.array([qc.catalogue[np.flatnonzero((qc.G[qc.catalogue]==qc.G[i]).all(1))[0]] for i in I])
        self.strict=strict
        A,C,h=physical(x)
        self.scale=-C*d['efl']
        self.bfd=(-A/C+x[24]*.05)*self.scale
        self.fno=d['fno']
        self.radius=h*d['efl']/(2*d['fno'])
        rep=qc.read('models/'+key+'.report.json')
        s=rep['prescription']['surfaces']
        assert np.isclose(self.radius,rep['prescription']['stop_radius_mm'],rtol=0,atol=2e-10)
        self.clear=np.array([q['clear_radius_mm'] for q in s])
        self.orig=np.r_[[1/q['radius_mm'] for q in s],[q['thickness_after_mm'] for q in s]]
        assert len(s)==12 and d['slot']==11 and not d['cement']
        self.map=qc.h[qc.catalogue]*np.array([1.,2.,1.])
        self.nn={}
    def evaluate(self,w,I,k=5):
        y=qc.pack(self.z,qc.G[I])
        A,C,h=physical(y)
        if C>=0 or h<=.12:
            w.stats['invalid_paraxial']+=1
            return None
        # Keep physical geometry fixed in spite of the host tracer's EFL gauge.
        efl=-self.scale/C
        fno=h*efl/(2*self.radius) if self.strict else self.fno
        g=y.copy()
        g[24]=(self.bfd/self.scale+A/C)/.05
        oracle=beam(0,k,w.slot)
        old=oracle.cfg[:2].copy()
        oracle.cfg[:2]=[efl,fno]
        try:
            vals=w.raw(g,0,k)
        finally:
            oracle.cfg[:2]=old
        if vals is None:return None
        assert np.max(abs(self.orig-oracle.S[:24]))<2e-9
        if self.strict:assert abs(self.radius-oracle.S[42])<2e-9
        r=vals[0][0]
        parts=r.reshape(5,-1)
        rms=float(np.linalg.norm(parts[:,:-1]))
        dist=float(parts[:,-1]@parts[:,-1])
        if self.strict:
            margin=self.clear-np.sqrt(oracle.rad.max(axis=1))
            margin[5]=1.
        else:
            margin=vals[1][0]
        s=np.r_[margin,.5-abs(efl-50),.08-abs(fno-4)]
        q=np.minimum(s,0.)
        cost=rms**2+dist+36.*float(q@q)
        if float(s.min())>=-1e-9 and dist==0.:w.stats['fixed_pass']+=1
        return State(y,I,0,cost,rms,float(s.min()),dist)
    def neighbor(self,i,k):
        if i not in self.nn:
            d=self.map-qc.h[i]*np.array([1.,2.,1.])
            ix=np.argsort(np.einsum('ij,ij->i',d,d))
            self.nn[i]=qc.catalogue[ix[1:]]
        return self.nn[i][k]

def screen(w,key,seed,strict,inverse=False):
    solver=Fixed(key,strict)
    found={}
    best=[]
    history=[]
    step=0
    seen={tuple(solver.I)}
    rng=np.random.default_rng(seed)
    top=[]
    try:
        if inverse:
            from r5rest_inverse import assemble
            top,info=assemble(solver,8,w.check)
            for k,v in info.items():
                if type(v)==int:w.stats['inverse_'+k]+=v
        while True:
            w.check();step+=1
            w.stats['generated']+=1
            if best and rng.random()<.55:
                root=best[int(rng.integers(len(best)))].I
                w.stats['pool_samples']+=1
            else:
                root=solver.I
                w.stats['regen']+=1
            I=root.copy()
            if step<=len(top) and step%4:
                I=top[step-1-step//4].copy()
                w.stats['inverse_sampled']+=1
            elif step<=6*24:
                j=(step-1)%6
                I=solver.I.copy()
                I[j]=solver.neighbor(I[j],(step-1)//6)
            else:
                m=1+int(rng.random()<.76)+int(rng.random()<.18)
                for i in rng.choice(6,m,replace=False):
                    ix=int(np.exp(np.log(len(qc.catalogue)-1)*rng.random()**1.55))-1
                    I[i]=solver.neighbor(I[i],ix)
            label=tuple(I)
            if label in seen:
                w.stats['repeated']+=1;continue
            seen.add(label)
            out=solver.evaluate(w,I)
            if out is None:continue
            found[label]=out
            w.stats['valid_jump']+=1
            if len(best)<5 or out.cost<best[-1].cost:
                best=sorted([*best,out],key=lambda x:x.cost)[:5]
                history.append((step,clock()-w.start,best[0].cost))
    except End:pass
    w.stats['distinct_attempted']+=len(seen)-1
    w.stats['pool_size']+=len(best)
    return sorted(found.values(),key=lambda x:x.cost),history

def check():
    from r5rest_engine import Work
    out=[]
    for key in ('f4n1','f4c','f4gAlt'):
        for strict in (True,False):
            f=Fixed(key,strict)
            w=Work(5.)
            base=f.evaluate(w,f.I,14)
            assert abs(base.rms-qc.read('models/'+key+'.json')['proxy_um'])<1.e-6
            for i in range(6):
                for j in (0,8,38,309):
                    ids=f.I.copy()
                    ids[i]=f.neighbor(ids[i],j)
                    f.evaluate(w,ids)
            out.append(dict(key=key,strict=strict,rms_um=base.rms,stats=w.stats))
    qc.save('r5rest_runs/frozen_test.json',out)
    print('strict and F-number controls',len(out),flush=True)
if __name__=='__main__':check()
