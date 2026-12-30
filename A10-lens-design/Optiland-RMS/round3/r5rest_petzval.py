"""Regenerate E4--6 as a whole through ABCD and field-curvature matching.

The objective remains the official three-color RMS. Equality of Petzval
sums is a proposal prior only. The E4/E5 and E5/E6 contacts are genuine
physical interfaces and remove the corresponding air interval.
"""
from r5rest_trace import qc,pb,OUT,count
from r5rest_engine import Work,End,finish_candidates,choose_glass,clock
from r5rest_frozen import Fixed
from r5rest_inverse import half
from time import process_time,monotonic
from pathlib import Path
import os,sys,numpy as np,platform
def roots(a,b,c):
    disc=b*b-4.*a*c
    z=-.5*(b+np.copysign(np.sqrt(disc),b))
    return z/a,c/z
def transfer(a,I,end=False):
    n=qc.G[I]
    A=np.ones(n.shape[::2]);D=A.copy()
    C=0.*A;B=(a[:,17,None]*A if end else C.copy())
    for i in range(6,12):
        m=n[:,i//2]
        p=a[:,i,None]*(m-1.)*(1-2*(i%2))
        C=C-p*A;D=D-p*B
        if end or i<11:
            t=a[:,12+i,None]/m if not i%2 else a[:,12+i,None]
            A=A+t*C;B=B+t*D
    return np.stack((A,B,C,D),-1).reshape(len(I),3,2,2)
def petz(a,I):
    return np.sum((a[:,6:12:2]-a[:,7:12:2])[...,None]*(1.-1./qc.G[I[:,3:]]),1)
class Rear:
    def __init__(self,key):
        self.f=Fixed(key);self.a=self.f.orig;self.I=self.f.I
        s=self.a[None,:];i=self.I[None,:]
        self.M=transfer(s,i)[0,1]
        self.N=transfer(s,i,True)[0]
        self.L=half(self.a,i,True)[0]
        self.P=petz(s,i)[0]
        self.T=self.a[18:23].sum();self.key=key
        self.r=self.f.clear[6:].reshape(3,2).max(1)
        # On-axis marginal height and 14-degree chief coordinates,
        # separately respecting entrance pupil magnification per color.
        l=self.L
        tan=np.tan(np.deg2rad(14.))
        self.height=self.f.radius/l[:,0,0]
        self.chief=-l[:,0,1]*tan/l[:,0,0]
        self.slope=tan
        self.imag=tan*49.5
    def solve(self,I,k,t5,t6,g,h,c9,c7,mask,match=True,shift=0.):
        assert mask in (0,8,16)
        A,B,C,D=self.M.ravel()
        n4,n5,n6=qc.G[I[:,3:],1].T
        s=self.T-t5-t6-g-h
        u=s/n4;v=t5/n5;w=t6/n6
        p0=k*(n4-1.)
        A=A+B*p0;C=C+D*p0
        B=B-u*A;D=D-u*C
        phi=self.P[1]+shift
        t=(1.-n5)*c9
        if mask==16:t=np.zeros_like(c9)
        def finish(c7,c8,c9,c10,c11):
            a=np.tile(self.a,(len(I),1))
            a[:,6:12]=np.column_stack([k,c7,c8,c9,c10,c11])
            a[:,18:23]=np.column_stack([s,g,t5,h,t6])
            return a
        if mask==8:
            assert np.all(g==0.)
            # E4/E5 true shared interface. Its two virtual air powers
            # coalesce. Let t be the free E5-to-air power, d=d0+d1*t.
            d0=v+h;d1=-v*h
            base=p0/n4-phi
            U=n4*n5
            c0=d0*base+(1.-w/B-d0*A/B)/U+(d0+w-B)/(w*n6)+d0*(B-d0-w*D)/(w*B*n6)
            c1=d1*base+d0/n5+(-h-d1*A/B)/U+(d1-w*v)/(w*n6)+d1*(B-2.*d0-w*D)/(w*B*n6)
            c2=d1/n5-d1*d1/(w*B*n6)
            def candidate(t):
                d=d0+d1*t
                joint=(1.-h*t-(w+d*A)/B)/d
                v0=joint/(n5-n4)
                K=(d+w*(1.-v*t)-B)/(w*d)
                f=(B-d-w*D)/(w*B)
                return finish(v0,v0,t/(1.-n5),K/(n6-1.),f/(1.-n6))
            return tuple(candidate(x) for x in (roots(c2,c1,c0) if match else (t,)))
        # Positive E4/E5 gap. Let p be the E4 exit power. E5/E6 is
        # either air-spaced or a shared surface of power K.
        d=v+h-v*h*t
        E0=B-g*A;E1=-g*B
        D0=D-g*C;D1=-g*D
        U=n5*n6 if mask==16 else n6
        W=w*d*U
        h0=p0/n4+t/n5+(1.-h*t)/(d*n5)+(d+w*(1.-v*t))/W-phi
        c2=E1/n4-E1**2/W
        c1=h0*E1+E0/n4-2.*E0*E1/W-B/n5+(E1-w*D1)/(w*n6)
        c0=h0*E0-E0**2/W-(w+d*A)/(d*n5)+(E0-d-w*D0)/(w*n6)
        def candidate(p):
            E=E0+E1*p
            q=(1.-h*t-(w+d*(A+B*p))/E)/d
            K=(d+w*(1.-v*t)-E)/(w*d)
            f=(E-d-w*(D0+D1*p))/(w*E)
            v0=K/(n6-n5 if mask==16 else n6-1.)
            return finish(p/(1.-n4),q/(n5-1.),v0 if mask==16 else c9,v0,f/(1.-n6))
        return tuple(candidate(x) for x in (roots(c2,c1,c0) if match else (c7*(1.-n4),)))
    def propose(self,rng,mask,mode,n=256):
        I=np.tile(self.I,(n,1))
        z=rng.random((n,11))
        j=3+int(rng.random()<.34)
        I[:,j:j+2]=choose_glass(rng,self.I[j:j+2],n,rng.random()<.13)
        a=self.a
        scales=10.**(-2.9+2.8*z[:,0])
        w=rng.normal(size=(n,7))*scales[:,None]
        k=a[6]+.009*w[:,0]
        t5=np.maximum(2.00001,a[20]+2.75*w[:,1])
        t6=np.maximum(2.00001,a[22]+.85*w[:,2])
        g=np.zeros(n) if mask==8 else np.maximum(.00001,a[19]*np.exp(w[:,3]*3.)+.23*np.maximum(w[:,3],0.))
        h=np.zeros(n) if mask==16 else np.maximum(.00001,a[21]+.91*w[:,4])
        c9=a[9]+.012*w[:,5]
        c7=a[7]+.015*w[:,6]
        d=1.e-4*w[:,6] if mode=='soft' else 0.
        with np.errstate(all='ignore'):
            out=self.solve(I,k,t5,t6,g,h,c9,c7,mask,mode!='abcd',d)
            a=np.concatenate(out,axis=0)
            idx=np.tile(I,(len(out),1))
            if mask==8:a[idx[:,3]==idx[:,4],7]=np.nan
            if mask==16:a[idx[:,4]==idx[:,5],9]=np.nan
        return a,idx
    def filter(self,a,I,mask,mode):
        # Loose geometry at the reference footprint. All final checks
        # re-aim and re-size the real aperture and all three rear blanks.
        nominal=self.r.copy()
        if mask==8:nominal[:2]=nominal[:2].max()
        if mask==16:nominal[1:]=nominal[1:].max()
        radius=np.repeat(nominal,2)
        g=a[:,18:23];c=a[:,6:12]
        r=np.minimum(radius[1:],radius[:-1])
        keep=np.array([j for j in range(5)if not(j%2 and mask&(1<<(j//2+3)))])
        sag=lambda x:x*r*r/(1.+np.sqrt(np.maximum(1.e-12,1.-(x*r)**2)))
        with np.errstate(invalid='ignore',over='ignore'):
            gap=g+sag(c[:,1:])-sag(c[:,:-1])
            b=np.minimum(gap[:,keep]-np.where(keep%2,0.,1.),0.)
            legal=np.isfinite(a).all(1)&(abs(c*radius).max(1)<1.025)&(b.min(1)>-.65)&(g[:,::2].min(1)>1.7)
            legal&=(abs(qc.G[I]-qc.G[self.I]).max((1,2))>2.e-5)|bool(mask)
        ix=np.flatnonzero(legal)
        if not len(ix):return ix,np.zeros(0)
        v=a[ix];L=I[ix]
        dM=(transfer(v,L,True)-self.N)@self.L
        h=dM[:,:,0,0]*self.height
        u=dM[:,:,0,0]*self.chief+dM[:,:,0,1]*self.slope
        x=np.sum(h*h+(u-u.mean(1)[:,None])**2,1)
        if mode in ('spectral','soft'):
            dP=(petz(v,L)-self.P)*(.5*self.imag**2)/(2.*self.f.fno)
            x+=np.sum(dP*dP,axis=1)
        x+=.0004*np.sum(b[ix]**2,axis=1)
        return ix,x
    def pack(self,a,I):
        z=self.f.z.copy()
        z[:12]=100.*a[:12]*self.f.scale
        z[12:23]=a[12:23]/self.f.scale
        return qc.pack(z,qc.G[I])
def validate():
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    checks=[]
    for key in ('f4n1','f4c','f4gAlt'):
        m=Rear(key)
        a=m.a
        data=[np.array([a[i]]) for i in (6,20,22,19,21,9,7)]
        old=m.solve(m.I[None,:],*data,0)
        err=float(min(np.abs(v-a).max() for v in old))
        assert err<1.e-8,err
        for mask in (0,8,16):
            rng=np.random.default_rng(531)
            u,I=m.propose(rng,mask,'spectral',4096)
            ok=np.isfinite(u).all(1)&(np.max(abs(u[:,6:12]),axis=1)<.3)
            ix,x=m.filter(u,I,mask,'spectral')
            z=transfer(u[ok],I[ok])[:,1]
            p=petz(u[ok],I[ok])[:,1]
            if mask==8:assert np.all(u[ok,7]==u[ok,8]) and np.all(u[ok,19]==0.)
            if mask==16:assert np.all(u[ok,9]==u[ok,10]) and np.all(u[ok,21]==0.)
            me=float(abs(z-m.M).max()) if len(p) else None
            pe=float(abs(p-m.P[1]).max()) if len(p) else None
            if len(p):assert me<3.e-9 and pe<3.e-9,(key,mask,me,pe)
            row=dict(key=key,mask=mask,checked=len(p),passed=len(ix),anchor=err,matrix=me,petz=pe)
            print(row,flush=True);checks.append(row)
    qc.save(OUT/'petzval.json',checks)
def one(key,seed,mode,seconds):
    w=Work(seconds)
    w.limit=w.start+.82*seconds
    z=Rear(key);rng=np.random.default_rng(seed)
    seen={};pool={};history=[]
    try:
        j=0
        while True:
            w.check()
            mask=(0,8,0,16,0,8)[j%6]
            j+=1
            a,I=z.propose(rng,mask,mode)
            w.stats['polynomials']+=256
            w.stats['roots']+=len(a)
            ix,x=z.filter(a,I,mask,mode)
            w.stats['nominal']+=len(ix)
            if not len(ix):continue
            advanced=0
            for row in np.argsort(x)[:14]:
                w.check()
                i=ix[row]
                labels=I[i]
                identity=mask,tuple(labels)
                value=float(x[row])
                if seen.get(identity,np.inf)<=value:continue
                seen[identity]=value
                if advanced>=3:break
                w.stats['generated']+=1
                y=w.state(z.pack(a[i],labels),labels,mask,5,6.)
                if y is None:continue
                w.stats['valid_jump']+=1;advanced+=1
                w.stats['bonded']+=int(mask!=0)
                cur=w.optimize(y,5,6.,20)
                if cur is None:continue
                if identity not in pool or cur.cost<pool[identity].cost:
                    pool[identity]=cur
            if pool:history.append([clock()-w.start,min(s.cost for s in pool.values())])
    except End:pass
    ranked=sorted(pool.values(),key=lambda s:s.cost)
    w.stats['distinct']=len(ranked)
    _,finish,_,_=finish_candidates(w,ranked,history,ranked[0].cost if ranked else None)
    cpu=clock()-w.start
    ok=sorted([s for s in finish if s.gap>=-5.e-7 and s.distloss==0.],key=lambda y:y.rms)
    result=dict(config=dict(anchor=key,seed=seed,method=mode,budget_cpu_s=seconds),
          stats=w.stats,rays=count(),history=history,cpu_s=cpu,wall_s=monotonic()-w.wall,
          within_cap=cpu<=seconds,proxy_pass=len(ok),proxy_total=len(finish),
          proxy_rms_um=ok[0].rms if ok else None,completed=[a.record() for a in finish])
    return result
def run(tag='test',seconds='3',keys='f4n1,f4c,f4gAlt',seeds='31,71,123',methods='abcd,petz,spectral,soft'):
    if tag=='test':return validate()
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15 and tag.isidentifier()
    root=OUT/tag;root.mkdir(exist_ok=True)
    versions={k:qc.sha(k) for k in ['r5rest_petzval.py','r5rest_engine.py','r5rest_frozen.py',
               'r5rest_trace.py','r5rest_inverse.py','r5rest_runs/trace.so','glass.json','excluded.json','runs/q4_catalog.json']}
    spec=dict(platform=platform.python_version(),numpy=np.__version__,seconds=seconds,keys=keys,
             seeds=seeds,methods=methods,inputs=versions)
    if (root/'precommit.json').exists():assert qc.read(root/'precommit.json')==spec
    else:qc.save(root/'precommit.json',spec)
    for seed in map(int,seeds.split(',')):
        for key in keys.split(','):
            for mode in np.random.default_rng(seed).permutation(methods.split(',')):
                p=root/(f'{key}_{seed}_{mode}.json')
                if p.exists():continue
                r=one(key,seed,str(mode),float(seconds))
                tmp=p.with_suffix('.tmp');qc.save(tmp,r);tmp.replace(p)
                print(key,seed,mode,r['cpu_s'],r['stats']['distinct'],r['proxy_rms_um'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
