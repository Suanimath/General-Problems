"""Lagrangian derivatives in actual F,d,C coordinates, including aimed rays.
Uses the same physical coordinates and order as f4_kkt. Scale by 1/625 for M.
Source substitutions are checked so f4_kkt can still be used independently.
"""
from f4_kkt import *
from scipy import linalg
import contextlib,io

def code():
    s=Path('f4_kkt.cpp').read_text()
    for a,b in [
        ('constexpr int N=25','constexpr int N=43'),
        ('&t,T ratio,','&t,const Jet<K>&ratio,'),
        ('T ratio[3][12],orig','D ratio[3][12],orig'),
        ('T glass=g[i/2*3+w];','D glass(g[i/2*3+w],25+i/2*3+w);'),
        ('?glass:1/glass','?glass:D(1)/glass'),
        ('i%2?1:glass','i%2?D(1):glass'),
        ('[i-1]:T(1)','[i-1]:D(1)'),
        ('B(t[j].v),ratio[k][j],','B(t[j].v),B(ratio[k][j].v),'),
        ('for(int field:{0,7,10,12,14}){','''int loc=40*(N+1);
  for(int field=0;field<=14;field++){
    bool counted=(field==0||field==7||field==10||field==12||field==14);'''),
        ('for(int i=-2;i<m;i++){','for(int i=-2;i<(counted?m:0);i++){'),
        ('if(tmp[j].v>mx[j].v)mx[j]=tmp[j];','''{
          if(tmp[j].v>mx[j].v)mx[j]=tmp[j];
          D range=tmp[j].root()*margin+extra;
          out[loc++]=range.v;
          for(int l=0;l<N;l++)out[loc++]=range.d[l];
        }'''),
        ('return cnt/26;', 'return (cnt==40*(N+1))?loc/(N+1):-1;')]:
        assert s.count(a)==1,(a,s.count(a))
        s=s.replace(a,b)
    return s
def compileboth():
    for fast in (True,False):
        args=['g++','-march=native','-std=c++17','-fPIC','-shared','-O3','-fno-math-errno','-ffp-contract=fast']
        if fast:args.append('-DFAST')
        out='runs/p4_joint'+('_fast'if fast else '')+'.so'
        subprocess.run([*args,'-x','c++','-','-o',out],input=code(),text=True,check=True)
        print('built',out,flush=True)
@lru_cache(None)
def engine(fast):
    f=ct.CDLL('runs/p4_joint'+('_fast'if fast else '')+'.so')
    f.run.argtypes=[ct.c_void_p]*3+[ct.c_int]*2+[ct.c_double if fast else ct.c_longdouble]*2+[ct.c_void_p]
    return f
if __name__=='__main__' and sys.argv[1]=='build':compileboth()


S43=np.r_[S,np.ones(18,dtype=T)]
class Joint(Local):
    def matrix(self,x,quad=(16,64),fast=False):
        self.steps[int(fast)]+=1
        dt=float if fast else T
        z=np.ascontiguousarray(x,dtype=dt)
        assert z.shape==(44,)
        q=grid(*quad,fast)
        out=np.empty((40+90*12,44),dtype=dt)
        rc=engine(fast).run(z.ctypes.data,z[26:].ctypes.data,q.ctypes.data,len(q),self.face,
                             self.cfg['rim_scale'],self.cfg['rim_extra'],out.ctypes.data)
        if rc!=len(out) or not np.isfinite(out).all():raise ValueError('failed ray')
        out=out.astype(T);out[:,1:]*=S43
        out[0]/=T(625)
        return out
    def lag(self,x,mu,q,fast=False):
        z=self.matrix(x,q,fast)
        return z[0,1:]-mu@z[self.ix,1:]
    def hess(self,x,mu,h,q=(16,64),fast=False):
        step=np.r_[np.ones(25,dtype=T),np.full(18,T('.05'))]*T(h)
        a=np.empty((43,43),dtype=T)
        t=time.monotonic()
        for j in range(43):
            d=np.zeros(44,dtype=T);d[1+j]=step[j]*S43[j]
            a[:,j]=(self.lag(x+d,mu,q,fast)-self.lag(x-d,mu,q,fast))/(2*step[j])
            if j in (0,24,42):print('column',j,'step',h,'seconds',time.monotonic()-t,flush=True)
        return a
def setup_joint(key='f4c'):
    file=np.load('runs/'+key+'_kkt.npz')
    b=Joint(read(key),file['active'].tolist() if 'active' in file.files else PRIMARY)
    x=np.r_[file['x'],b.glass.ravel()]
    mu=file['lambda_final']/T(625)
    return b,x,mu

def smoke_joint(key='f4c'):
    b,x,mu=setup_joint(key)
    for fast in (True,False):
        t=time.monotonic()
        z=b.matrix(x,fast=fast)
        elapsed=time.monotonic()-t
        orig=b.eval(x[:26],fast=fast);orig[0]/=625
        print('smoke',fast,float(z[0,0]),elapsed,vmax(z[:40,:26]-orig),vmax((z[0,1:]-mu@z[b.ix,1:])[:25]),flush=True)
        assert vmax(z[:40,:26]-orig)<(2.e-8 if fast else 1.e-12)
    print('radii',z[28:40,0])
    print('closest',[(ALL[i],float(v))for i,v in enumerate(z[1:28,0])if v<.1])
    print('gradient',(z[0,26:]-mu@z[b.ix,26:]).reshape(6,3))
    print('slots',np.argmax(z[40:,0].reshape(90,12),axis=0))
if __name__=='__main__' and sys.argv[1]=='smoke':smoke_joint(*sys.argv[2:])


def raw_hess(key,tag):
    b,x,mu=setup_joint(key)
    z=b.matrix(x)
    step=[T(s)for s in ('4.e-6','2.e-6','1.e-6')]
    history=[]
    for j,h in enumerate(step):
        a=b.hess(x,mu,h)
        history.append(a)
        print('antisym',vmax(a-a.T),vmax(a-a.T)/vmax(a),flush=True)
        np.savez('runs/'+tag+'_raw.npz',jets=z,steps=step[:j+1],H=history,mu=mu,x=x,target=b.target(),active=b.ix-1,key=key)
if __name__=='__main__' and sys.argv[1]=='raw':raw_hess(*sys.argv[2:])


def schur(H,A,refine=2):
    """Symmetric KKT in score units, primal g>=0, L = M - mu@g."""
    hzz,hzn=H[:25,:25],H[:25,25:]
    az,an=A[:,:25],A[:,25:]
    big=kkt(hzz,az)
    rhs=np.vstack((-hzn,an))
    assert vmax(big-big.T)<1.e-22
    def solve_sym(y):
        return linalg.solve(big.astype(float),y.astype(float),assume_a='sym').astype(T)
    sol=solve_sym(rhs)
    for _ in range(refine):sol+=solve_sym(rhs-big@sol)
    Z,L=sol[:25],sol[25:]
    red=H[25:,25:]+hzn.T@Z-an.T@L
    t=np.vstack((Z,np.eye(18,dtype=T)))
    stats=dict(stationarity=vmax(hzz@Z-az.T@L+hzn),feasibility=vmax(az@Z+an),
            anti_before=vmax(red-red.T),rel_anti=vmax(red-red.T)/vmax(red),congruence=vmax(red-t.T@H@t),
            Kcond=float(np.linalg.cond(big.astype(float))))
    return Z,L,(red+red.T)*T(.5),stats

def extract(tag='p4sch',prefix='p4s'):
    raw=np.load('runs/'+tag+'_raw.npz')
    z,mu,x,ix,target=(raw[k] for k in ('jets','mu','x','active','target'))
    assert len(raw['H'])>=2
    g=z[0,1:];f=z[0,0]
    A=z[ix+1,1:]
    sl=z[ix+1,0]-target
    grad=g-mu@A
    redg=grad[25:]
    stats=[];earlier=None
    for h1,h2 in zip(raw['H'][:-1],raw['H'][1:]):
        a=(4*h2-h1)/3;H=(a+a.T)*T(.5)
        Z,L,R,u=schur(H,A)
        item=dict(anti_full=vmax(a-a.T),rel_anti_full=vmax(a-a.T)/vmax(a),**u)
        if earlier is not None:
            item.update(delta_Z=vmax(Z-earlier[0]),delta_L=vmax(L-earlier[1]),delta_R=vmax(R-earlier[2]),
                        relative_R=vmax(R-earlier[2])/vmax(R))
        earlier=(Z,L,R)
        stats.append(item)
    E=x[24]/S[23]
    eigen,null,restricted=eiginfo(H[:25,:25],A[:,:25])
    local_check=Path('runs/'+str(raw['key'])+'_local.npz')
    prv=np.load(local_check)['combined'] if local_check.exists() else np.load('runs/'+str(raw['key'])+'_kkt.npz')['H']
    checks=dict(score=float(f),key=str(raw['key']),geometry=25,materials=18,
        coord='element-major, three real indices F, d, C. Geometry scaled by f4_kkt.S',
        measure='M = squared RMS in square micrometres / 625. L=M-mu·a, feasible a>=0',
        stationarity=vmax(grad[:25]),primal=vmax(sl),complementarity=vmax(sl*mu),min_mu=float(min(mu)),
        euler_residual=float(2*f-mu@(A[:,23]*E)),euler_direct=float(2*f-g[23]*E),
        steps=plain(raw['steps']),mat_step_ratio=.05,active=[ALL[i] for i in ix],prices=plain(mu),
        reduced_gradient=plain(redg.reshape(-1,3)),reduced_eigenvalues=plain(np.linalg.eigvalsh(R.astype(float))),
        geometry_eigenvalues=plain(eigen),Hzz_crosscheck=vmax(H[:25,:25]-prv/625),
        crosscheck_source='dense independent geometry' if local_check.exists() else 'geometry-only KKT initial Hessian',
        diagnostics=stats)
    print('checks',prefix,checks['score'],checks['euler_residual'],checks['Hzz_crosscheck'],stats[-1],flush=True)
    assert min(eigen)>0 and stats[-1]['feasibility']<1.e-9 and stats[-1]['stationarity']<1.e-9
    write(prefix+'_schur',checks)
    np.savez('runs/'+prefix+'_schur.npz',z=z,mu=mu,x=x,active=ix,target=target,g=g,H=H,A=A,
        f=f,r=redg,Z=Z,L=L,R=R,limits=Local(read(str(raw['key'])),list(range(27))).target(),
        key=raw['key'])
if __name__=='__main__' and sys.argv[1]=='schur':extract(*sys.argv[2:])


def slopes(prefix='p4s',batches='all'):
    p=dict(np.load('runs/'+prefix+'_schur.npz'))
    x,mu,Z,L,r,R,H=[p[k]for k in ('x','mu','Z','L','r','R','H')]
    b=Local(read(str(p['key'])),p['active'].tolist())
    mu=mu*625;L=L*625;Hzz=H[:25,:25]*625
    eye=np.eye(18,dtype=T)
    rng=np.random.default_rng(87021)
    cases=[('n'+str(j),v)for j,v in enumerate(eye)]
    for name,n in [('E1E2',2),('E1E4',4),('all',6),('coupled',6)]:
        d=np.zeros(18,dtype=T)
        d[:3*n]=rng.normal(size=n)[:,None].repeat(3,axis=1).ravel()+rng.normal(size=n*3)*.0006
        if name=='E1E4':d[3:9]=0
        cases.append((name,d))
    if batches=='short':cases=cases[:2]+cases[-2:]
    results=[]
    def value(d):
        b.glass=(x[26:]+d).reshape(6,3)
        z=offset(x[:26],Z@d)
        lm=mu+L@d
        for it in range(6):
            F,g,e,A=b.sample(z)
            y=linearized(Hzz,A,g,lm,e)
            if vmax(y[:25])<1.e-10 and vmax(e)<3.e-14 and vmax(g-lm@A)<4.e-10:break
            z=offset(z,y[:25]);lm+=y[25:]
        assert min(lm)>0. and vmax(e)<2.e-11
        # Return the derivative of the geometry solver's mu in um^2 units,
        # since the predictor L was converted to those units above.
        return F/625,z,lm,vmax(g-lm@A)/625,vmax(e)
    for name,v in cases:
        v/=np.linalg.norm(v)
        h=T('5.e-5')/max(T(1),vmax(Z@v))
        fp,zp,lp,u,p1=value(v*h)
        fm,zm,lm,w,p2=value(-v*h)
        gd=(fp-fm)/(2*h);gz=(zp-zm)[1:]/(2*h*S);gm=(lp-lm)/(2*h)
        curvature=(fp+fm-2*p['f'])/h**2
        a=abs(float(gd-r@v));err=a/(abs(float(r@v))+1.e-14)
        b1=dict(direction=name,step=float(h),prediction=float(r@v),observed=float(gd),
            abs_error=a,relative=err,dZ_relative=vmax(gz-Z@v)/vmax(Z@v),dmu_relative=vmax(gm-L@v)/vmax(L@v),
            curvature=float(v@R@v),observed_curvature=float(curvature),primal_inf=max(p1,p2),stationarity_inf=max(u,w))
        results.append(b1)
        print('reopt',name,'relative',err,b1['dZ_relative'],b1['dmu_relative'],flush=True)
    info={k:max(d[k]for d in results)for k in ('abs_error','relative','dZ_relative','dmu_relative','primal_inf','stationarity_inf')}
    write(prefix+'_slope_'+batches,dict(rows=results,maxima=info,geometry_calls=b.steps[0]))
    print('max',info,flush=True)
if __name__=='__main__' and sys.argv[1]=='slopes':slopes(*sys.argv[2:])

