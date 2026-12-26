"""Check implicit pupil derivatives, a new integration path, and finite coverage.
Uses only the previously archived DG32 examples and the public reference.
"""
from mechanical import *
from pathway import *
from physical_psf import real_check
from check_fast import check

def directions(z,guard,idx):
    L=Image(Cap(),guard,beta=.07,lat=.4,cylinder=True,shop=FULL)
    e=samples('5c',5);pv=7;sign=np.sign(z[pv])
    old=check(L,z,e)
    Y,C,_=e.real(z,True)
    r=rim(z,True)
    Q=np.where(C[:,0:1]>=r[:,0:1],C,r)
    ref,A=constraints(z,Q,True,L,pv,sign,Y[0])
    eng=Mechanical(L,e,pv,sign)
    _,h,G,_=eng.work(z,True)
    err=[np.max(abs(h-ref)),np.max(abs(G-A))]
    require(max(err)<1.e-9,'combined nominal and physical')
    rng=np.random.default_rng([26122601,idx])
    fd=[];full=[]
    for _ in range(9):
        v=rng.normal(size=37)*np.r_[np.full(10,.1),np.ones(9),np.ones(18)*.008]
        step=2.e-5
        a,b,c,d=[rim(z+t*step*v)[:,0] for t in [-2,-1,1,2]]
        diff=(a-8.*b+8.*c-d)/(12.*step)
        fd.append(max(abs(diff-r[:,1:]@v)))
        a,b,c,d=[eng.work(z+t*step*v)[1] for t in [-2,-1,1,2]]
        diff=(a-8.*b+8.*c-d)/(12.*step)
        full.append(max(abs(diff-G@v)))
    require(max(fd)<3.e-7,'implicit rim')
    # General field maxima are a separate verification, not an identity.
    angles=np.linspace(0.,14.,11)
    rcheck=real_check(z,angles,nr=8,nt=32,rim=72,guard=guard)
    delta=np.asarray(rcheck['heights'])-r[:,0]
    return dict(nominal=old,FD=fd,combined_FD=full,eval=err,cost=L.stop_bill,
                extra_vs_meridian=delta,rim=r[:,0],physical_gap=rcheck['common_gap'],
                real_max=rcheck['max_rms'],aperture_min=rcheck['min_gap'])

def main():
    root=DATA/'LD01c';guard=Guard(root)
    designs=read(DATA/'DG32/subset.json')
    designs['DG15_ref']=read(DATA/'DG15/candidates.json')['public_2']
    out=[]
    for j,(key,v) in enumerate(designs.items()):
        dest=root/f'{key}.json'
        if not dest.exists():
            z,g=point(v)
            a=directions(z,guard,j)
            save(dest,dict(q=v['q'],ids=v['ids'],**a))
        t=read(dest);out.append(t)
        print(key,*['%.4g'%max(t[s])for s in ['FD','combined_FD','extra_vs_meridian']],t['physical_gap'],flush=True)
        guard.tick(j+1,len(designs))
    print('max',*[max(max(t[k])for t in out)for k in ['FD','combined_FD','extra_vs_meridian']])
if __name__=='__main__':main()

