"""Aperture expansion at any legal stop. Each scaled ray has its own d
paraxial reference launched from its EXACT aimed entrance coordinate. A shift
of this coordinate leaves the paraxial image invariant. Never subtract
two nearly equal aim points to obtain their divided difference.
"""
from d5_scale import *
from d5_scaledirect import physical_source
def allsource(source):
    a=scaled(source)
    i=a.index('// Real spherical optics')
    j=a.index('    for(int f=0;f<3;f++){',i)
    a=a[:i]+'''    // First zero-weight chief row carries scale and dispersion ratio.
    const double E=P[0],beta=P[1],tau=sqrt(E);
    if(E<0.||E>2.5||beta<0.||beta>5.)return -6;
    Path scaled=l;
    scaled.stop*=tau;
    for(int k=0;k<3;k++)for(int j=0;j<5;j++)
        scaled.N[k][j]=l.N[1][j]+E*beta*(l.N[k][j]-l.N[1][j]);
'''+a[j:]
    i=a.index('            double X=P[3*j]*6.25')
    j=a.index('            const double am=X*si;',i)
    a=a[:i]+'''            double X,Y;
            double px=j?P[3*j]*l.stop:0.,py=j?P[3*j+1]*l.stop:0.;
            if(E>0.&&slot!=10){
                double err;
                if(!scaled.aim(k,tau*px,tau*py,tau*si,co,X,Y,err))return -2;
                miss=max(miss,err);
                X/=tau;Y/=tau;
            }else{X=px/l.a[1];Y=(py-l.b[1]*si)/l.a[1];}
            double ux=0.,uy=si;
            double du=0.,dv=0.,dx=-si*si/(1.+co)*X,dy=-si*si/(1.+co)*Y;
'''+a[j:]
    a=a.replace('                prev=(d[i]-E*t)*b/sqrt(b*b-E*(pu*pu+pv*pv));','''                const double inv_cos=b/sqrt(b*b-E*(pu*pu+pv*pv));
                prev=(d[i]-E*t)*inv_cos;
                if(i==1&&slot==4){
                    walk=min(walk,(d[i]*l.frac-E*t)*inv_cos);
                    prev=d[i]*(1.-l.frac)*inv_cos;
                }
                if(i==3&&slot==11)walk=min(walk,prev);''')
    a=a.replace('    d[3]=ref+E*df;','    d[3]=ref+E*df;l.stop=scaled.stop;')
    assert 'l.stop=scaled.stop;' in a and 'const double inv_cos='in a
    return a
def literal_source(a):
    a=physical_source(a)
    a=a.replace('stop=6.25*sqrt(2.*z[7])*abs(a[1]);','stop=6.25*abs(a[1]);')
    a=a.replace('auto c=l.c;auto d=l.d;', 'auto c=l.c;auto d=l.d;l.stop*=sqrt(P[0]);')
    a=a.replace('2.*z[7]', 'P[0]')
    a=a.replace('P[3*j]*l.stop,P[3*j+1]*l.stop','j?P[3*j]*l.stop:0.,j?P[3*j+1]*l.stop:0.')
    return a
@lru_cache(None)
def lib(direct):
    return use_with(kernel.__wrapped__,dict(scaled=literal_source if direct else allsource))()
def raynodes(E,beta):
    def shifted(*values):
        p=nodes(*values).copy()
        assert not p[0].any()
        p[0,:2]=[E,beta]
        return p
    return shifted
def ray(x,i,s,E=1.,beta=1.,n=6,m=12,direct=False):
    g=G[i] if np.shape(i)==(2,) else i
    if direct:g=g[:,1:2]+(g-g[:,1:2])*E*beta
    fn=use_with(ref.trace,dict(kernel=lambda:lib(direct),nodes=raynodes(E,beta)))
    return fn(x,g,s,n,m)
@lru_cache(None)
def gpuall():
    import d4_gpu as g
    import cupy as cp
    mod=cp.RawModule(code=allsource(g.source()),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    launcher=use_with(g.launch,dict(module=lambda:mod))
    return use_with(g.solve,dict(launch=launcher))
def fit(z,i,s,E,beta,n,m,k,mu=1.,damp=.01,limit=.8,eps=1.e-5,amin=.42,on_gpu=False,mode=5):
    point=raynodes(E,beta)
    if on_gpu:
        method=use_with(gpuall(),dict(nodes=point))
        return method(z,i,s,n,m,k,eps=eps,amin=amin,mu=mu,damp=damp,limit=limit,freeF=int(mode&1))
    method=use_with(solver.batch,dict(kernel=lambda:lib(False),nodes=point))
    return method(z,i,s,n,m,k,eps=eps,amin=amin,mu=mu,damp=damp,limit=limit,mode=mode)
def test(tag='d5_allstop'):
    start=time.monotonic()
    items=[]
    for src in ('d5_sphAFit','d5_apexAFit','d5_siblings','d5_liftFit'):
        d=np.load('models/'+src+'.npz')
        rng=np.random.default_rng(213326)
        for h in np.unique(d['s']):
            inds=np.flatnonzero(d['s']==h)
            for idx in rng.choice(inds,min(len(inds),36),replace=False):
                items.append((d['z'][idx].copy(),d['I'][idx],int(h)))
    x,i,_=load('d5_bestApex')
    for s in (10,0,1,2,3,4,11):
        for pos in (0.,.25,.5,.75,1.):
            q=x.copy();q[7]=pos;items.append((q,i,s))
    results=[]
    for s in sorted(set(q[-1]for q in items)):
        comp=[];bad=0;both=0;first=0
        for x,i,k in items:
            if k!=s:continue
            for E,beta in [(0.,1.),(.025,.6),(.24,1.34),(.78,.65),(1.,1.),(1.1,1.)]:
                try:r,g,u=ray(x,i,k,E,beta,3,5)
                except ArithmeticError:r=None
                try:
                    if E==0.:y,h,v=ray(x,i,k,E,beta,2,4)
                    else:y,h,v=ray(x,i,k,E,beta,3,5,True)
                except ArithmeticError:y=None
                if r is None or y is None:
                    bad+=int((r is None)!=(y is None))
                    both+=int((r is None)==(y is None));continue
                if E==0.:
                    comp.append([abs(r@r-y@y)/max(.0005,r@r),abs(u[21]-v[21]),0.]);first+=1
                else:
                    comp.append([np.linalg.norm(r-y/E**1.5)/max(.025,np.linalg.norm(r)),abs(u[21]-v[21]/E),
                                 abs(g[0]-((h[0]-.005)/E+.005))])
        row=dict(stop=s,total=len(comp),cubic=first,failed=both,disagree=bad,errors=np.max(comp,0).tolist()if comp else [])
        print(row,flush=True);results.append(row)
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(checks=results,elapsed=time.monotonic()-start),indent=1)+'\n')
if __name__=='__main__':test(*sys.argv[1:])

