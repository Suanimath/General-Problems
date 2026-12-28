"""Follow optical stationary shapes around loops in field and spectral weights.

Only endpoints at the original weights, aperture, field angles and dispersion
are tabulated as exploratory scores. Intermediate systems are not prescriptions.
"""
from f4_trisurf import *
BASE=np.ones(11)
def build_loops():
    s=Path('runs/f4_branch.cpp').read_text()
    def sub(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    sub('T glass=g[i/2*3+w];','T glass=g[i/2*3+1]+p[38]*(g[i/2*3+w]-g[i/2*3+1]);')
    sub('stop=height*efl/(fno*2);','stop=height*efl*p[37]/(fno*2);')
    sub('  for(int field:{0,7,10,12,14}){','''  int fi=0;
  for(int field:{0,7,10,12,14}){
    T fw=p[28+fi++];''')
    sub('T a=pi*field/180','T a=pi*field*p[36]/180')
    sub('T wt=quad[3*i+2]/3;','T wt=quad[3*i+2]*p[33+k]/3;')
    sub('add(ix,wt);add(iy,wt);','add(ix,wt*fw);add(iy,wt*fw);')
    sub('add(sy,-1);','add(sy,-fw);')
    sub('total=total+(s2-sy*sy)*200000;','total=total+(s2-sy*sy)*(fw*200000);')
    Path('runs/f4_loops.cpp').write_text(s)
    subprocess.run(['g++','-std=c++17','-DFAST','-march=native','-O3','-fno-math-errno','-fPIC','-shared',
               'runs/f4_loops.cpp','-o','runs/f4_loops.so'],check=True)
@lru_cache(None)
def loops_module():
    lib=ct.CDLL('runs/f4_loops.so')
    lib.run.argtypes=library(True).run.argtypes
    return lib
class Loop(Branch):
    setting=BASE
    def values(self,x,quad=(5,12),alpha=1.):
        self.count+=1
        assert x.shape==(26,)
        p=np.r_[x,float(alpha),float(self.home),self.setting].astype(float)
        assert len(p)==39
        q=grid(*quad,True);out=np.empty(62*26+N*N)
        ok=loops_module().run(p.ctypes.data,self.glass.ctypes.data,q.ctypes.data,len(q),self.face,
                      self.cfg['rim_scale'],self.cfg['rim_extra'],out.ctypes.data)
        if not ok:return None
        assert ok==len(out)
        if not np.isfinite(out).all():return None
        z=out[:62*26].reshape(62,26);z[:,1:]*=sc
        z[:,0]-=self.horizon
        H=out[62*26:].reshape(N,N)*sc[:,None]*sc[None,:]
        a=z[self.ix]
        return z[0,0],z[0,1:],a[:,0],a[:,1:],H
def config(fields=None,colors=None,field=1.,pupil=1.,dispersion=1.):
    def weights(sequence,k):
        z=np.ones(k)*.0001
        if sequence is not None:z[sequence]=1.
        return z/z.mean()
    return np.r_[weights(fields,5),weights(colors,3),field,pupil,dispersion]
def bank():
    single=[config([j])for j in range(5)]+[config(colors=[j])for j in range(3)]
    single.extend([config(field=.25),config(field=1.085),config(pupil=.38),config(pupil=1.15),
                   config(dispersion=.01),config(dispersion=1.85),config(fields=[0,4]),config(colors=[0,2])])
    places=[([j],(v,))for j,v in enumerate(single)]
    for a,b in [(8,12),(10,12),(9,12),(0,12),(4,12),(8,10),(8,13),(12,14),(3,0),(15,6),(11,12),(1,4)]:
        places.extend([([a,b],(single[a],single[b])),([b,a],(single[b],single[a]))])
    return places
def smoke_loop():
    b=Loop(read('f4c'));x=b.origin;old=Branch(read('f4c'))
    assert max(vmax(a-u)for a,u in zip(b.values(x),old.values(x)))<1.e-8
    b.setting=config([0,4],[2],.8,.8,.35)
    v,g,c,A,H=b.values(x)
    d=np.random.default_rng(1207633).normal(size=N);d/=np.linalg.norm(d)
    h=1.e-6;p=b.values(shifted(x,h*d));m=b.values(shifted(x,-h*d))
    err=abs((p[0]-m[0])/(2*h)-g@d)/max(1.e-3,abs(g@d))
    print('loop derivative',err)
    assert err<2.e-6
def walk(b,x,target):
    anchor=b.setting
    if np.array_equal(target,anchor):return x,1.,[]
    step=.3;progress=0.;history=[]
    for j in range(30):
        eta=min(1.,progress+step)
        b.setting=(1.-eta)*anchor+eta*target
        y=optimize(b,x,1.,[(4,10,1.,.015,23),(6,14,90.,.008,20)])
        r=details(b,y,(7,16))if y is not None else {}
        if r.get('rms',9.)>1.2 or r.get('margin',-1.)<-.03:
            step*=.42
            if step<.018:break
            continue
        x=y;progress=eta;step=min(.42,step*1.35)
        history.append([float(eta),r['rms'],r['margin']])
        if eta==1.:break
    b.setting=(1.-progress)*anchor+progress*target
    return x,progress,history
def loops(key='f4c',label='f4loopA'):
    model,x0=geometry(key)
    b=Loop(model.cfg);records=[];samples=[]
    for j,(ids,path)in enumerate(bank()):
        x=x0.copy();b.setting=BASE;trace=[];legs=[]
        for endpoint in path:
            x,progress,history=walk(b,x,endpoint)
            legs.append(x.copy());trace.append(history)
            if progress<1.:break
        far=x.copy()
        x,ret,history=walk(b,x,BASE)
        b.setting=BASE
        y,check=trial(b,x)
        d=vmax(position(far,x0))
        print(ids,'distance',d,'return',ret,'end',short(check),'stage',check.get('stage'),flush=True)
        records.append(dict(route=ids,legs=trace,return_path=history,return_success=ret==1.,furthest_step=d,result=check))
        samples.append(np.stack([legs[0],far,x,y]))
        np.savez('runs/'+label+'.npz',x=np.stack(samples))
        write(label,dict(key=key,records=records,evals=b.count,intermediate_physical=False))
if __name__=='__main__':
    if sys.argv[1]=='build':build_loops();smoke_loop()
    else:loops(*sys.argv[1:])
