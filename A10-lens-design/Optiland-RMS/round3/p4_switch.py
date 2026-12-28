"""A local KKT switch model for both changes of contact and changes of
footprint.  Coordinates are actual F,d,C. All optical merit derivatives
and multipliers use official M units. No extrapolation is a true score.
"""
from p4_pool import *
from p4_joint import code
from q4_tune import dual
from scipy.linalg import solve_triangular,solve
import json

@lru_cache(None)
def auxiliary():
    text=code().split('extern "C" int run')[0]+r"""
extern "C" int extra(const T*p,int face,T*out){
 System sys;sys.set(p,p+26,face);
 int m=0;
 auto take=[&](D z){out[m++]=z.v;for(int j=0;j<N;j++)out[m++]=z.d[j];};
 for(int j=0;j<12;j++)take(sys.c[j]);
 for(int field=1;field<=14;field++){
    T a=acos(T(-1))*field/180;
    D ix,iy;
    if(!sys.shoot(sin(a),cos(a),0,0,1,ix,iy,nullptr))return -1;
    take(iy/(sys.efl*tan(a))-D(1));
 }
 return m;
}
"""
    dest=Path('runs/p4_aux.so')
    if not dest.exists() or min(dest.stat().st_mtime-Path(fn).stat().st_mtime for fn in ('f4_kkt.cpp','p4_joint.py','p4_switch.py'))<0:
        subprocess.run(['g++','-march=native','-O3','-std=c++17','-shared','-fPIC','-x','c++','-','-o',str(dest)],input=text,text=True,check=True)
    f=ct.CDLL(str(dest)).extra
    f.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]
    return f

def extra(p):
    a=np.empty((26,44),np.longdouble)
    x=np.ascontiguousarray(p['x'],dtype=np.longdouble)
    k=auxiliary()(x.ctypes.data,p['cfg']['slot']-6,a.ctypes.data)
    assert k==a.size
    a[:,1:26]*=S
    return a[:12].astype(float),a[12:].astype(float)

def heights(rim,q):
    return (rim.reshape(-1,44)@q).reshape(90,12)

def maxima(U):
    k=U.argmax(0);v=U[k,np.arange(12)]
    face=v.reshape(6,2).argmax(1)+np.arange(0,12,2)
    r=v[face]
    full=np.repeat(face,2)
    use=full.copy()
    use[1:11:2]=np.where(r[:-1]<r[1:],face[:-1],face[1:])
    return k,face,use,full

class Switch:
    def __init__(self,p,reg=2.e-7):
        h=p['H'];self.reg=reg
        self.p=p
        self.Q=h[:25,:25]+np.diag(np.full(25,reg))
        L=np.linalg.cholesky(self.Q)
        self.W=solve_triangular(L.T,np.eye(25),lower=False)
        self.Z,self.L,self.R=fixed(p,reg)
        self.A=p['A'][:,:25]
        r=p['z'][40:].reshape(90,12,44).copy()
        self.ref=p['z'][28:40]
        # All rays terminate at the same stop radius on surface 5.
        stop=p['cfg']['slot']-6
        assert np.max(abs(r[:,stop]-self.ref[stop]))<1.e-8
        r[:,stop]=self.ref[stop]
        self.rim=r
        k,face,u,f=maxima(r[:,:,0])
        self.stop=stop;self.sel=k;self.faces=face;self.u=u
        c,d=extra(p);self.c=c
        al=np.c_[p['slack'],p['J']]
        e=np.eye(1,44)[0]
        self.refedge=self.ref[u];self.refblank=self.ref[f]
        def sagdiff(c,r):return c*r/np.sqrt(1.-(c*r)**2)
        r0=self.refedge[:-1,0]
        self.coeff=sagdiff(c[1:,0],r0)-sagdiff(c[:-1,0],r0)
        # Include both signs of cap curvature and both distortion signs.
        cap=c*self.refblank[:,0,None]+(self.refblank-self.refblank[:,:1]*e)*c[:,:1]
        self.orig=np.vstack((al,.9999*e-cap,.9999*e+cap,
                (.9999999999*e-al[25]),(.15999999999*e-al[26]),.02*e-d,.02*e+d))
        assert len(self.orig)==81
        self.prev=None
    def facets(self,q):
        v=heights(self.rim,q)
        k,face,u,f=maxima(v)
        edge=self.rim[k[u],u]
        blank=self.rim[k[f],f]
        C=self.orig.copy()
        C[1:22:2]+=(edge-self.refedge)[:11]*self.coeff[:,None]
        dc=(blank-self.refblank)*self.c[:,0,None]
        C[27:39]-=dc;C[39:51]+=dc
        chg=int((k!=self.sel).any())+2*int((face!=self.faces).any())+4*int((u!=self.u).any())
        return C,chg


    def compute(self,dn,limit=8,inspect=False):
        """Strongly convex local model, solved by its normalized dual.
        Resolve a footprint change, including any change of the radius that
        limits an air gap. Reject unresolved or infeasible predicted steps.
        """
        p=self.p;W=self.W
        z0=self.Z@dn
        mu0=p['mu']+self.L@dn
        base=p['r']@dn+.5*dn@self.R@dn
        q0=np.r_[1.,z0,dn]
        grad=self.A.T@mu0
        y0=-grad@W
        f0=u0=v0=0
        C,u0=self.facets(q0)
        s0=C@q0
        tag=int(min(mu0)<-1.e-13)+2*int(min(s0)<-1.e-9)+4*int(bool(u0))
        y=np.zeros(25);mu=np.zeros(len(C));mu[p['active']]=mu0
        recheck=0;best=None;delta=np.zeros(25);cnum=0
        for n in range(limit):
            B=C[:,1:26]
            K=B@W
            scales=np.maximum(1.e-18,np.linalg.norm(K,axis=1))
            b=(C@q0+K@y0)/scales
            U=K/scales[:,None]
            D=U@U.T
            try:
                m=dual(D,b,1.e-13)
            except (np.linalg.LinAlgError,RuntimeError,ValueError):break
            mu=m/scales
            delta=W@(y0+m@U)
            q=q0.copy();q[1:26]+=delta
            sl=C@q
            residual=grad+self.Q@delta-mu@B
            if min(sl)<-2.e-9 or np.max(abs(sl*mu))>1.e-11 or np.max(abs(residual))>1.e-9:
                # One algebraic correction with the selected set, in the
                # original metric. Use the same sign on both constraint blocks.
                idx=np.flatnonzero(m>1.e-14);Az=B[idx]
                if len(idx)>25:break
                KK=np.block([[self.Q,-Az.T],[-Az,np.zeros((len(idx),len(idx)))]])
                try:
                    fix=solve(KK,np.r_[-residual,sl[idx]],assume_a='sym',check_finite=False)
                except np.linalg.LinAlgError:break
                delta+=fix[:25];mu[idx]+=fix[25:]
                q[1:26]=z0+delta
                cnum+=1
            CC,chg=self.facets(q)
            ss=CC@q
            station=grad+self.Q@delta-mu@CC[:,1:26]
            primal=max(0.,-float(min(ss)))
            comp=float(np.max(abs(mu*ss)))
            stat=float(np.max(abs(station)))
            du=max(0.,-float(min(mu)))
            if not np.isfinite(q).all() or not np.isfinite(ss).all():break
            if primal<5.e-8 and stat<2.e-9 and comp<2.e-11 and du<1.e-11:
                dz=q[1:26]
                d_cost=base+delta@grad+.5*(delta@self.Q@delta)
                flags=int((mu[p['active']]<1.e-14).any())+2*int(np.any(np.delete(mu,p['active'])>1.e-14))+4*int(bool(chg))
                price=np.array([base,d_cost,max(abs(z0)),max(abs(dz)),min(mu0),min(s0),tag,flags,n+1,
                      primal,du,stat,comp,ss[10],ss[19],ss[14],ss[15],cnum,chg])
                if inspect:return price,dz,mu,CC,ss
                return price,dz
            if np.array_equal(CC,C):break
            C=CC;recheck+=1
        row=np.full(19,np.nan)
        row[[0,2,4,5,6,8,17]]=[base,max(abs(z0)),min(mu0),min(s0),tag,n+1,cnum]
        return row,np.full(25,np.nan)

def compare(source,tag,reg='2.e-7',test='0'):
    f=np.load('models/'+source+'.npz')
    p=get(str(f['source']))
    w=Switch(p,float(reg))
    ids=f['I'];n=int(test)
    if n:ids=ids[np.random.default_rng(9125).choice(len(ids),n,replace=False)]
    print('sample',w.compute(np.zeros(18))[0],len(ids),flush=True)
    stats=[];shape=[];start=time.monotonic()
    for j,x in enumerate(diff(p,ids)):
        r,d=w.compute(x);stats.append(r);shape.append(d)
        if j%5000==4999:print('row',j,'seconds',time.monotonic()-start,flush=True)
    a=np.asarray(stats);ok=np.isfinite(a[:,1])
    print('events',np.bincount(a[:,6].astype(int)),'resolved',int(ok.sum()),'final',np.bincount(a[ok,7].astype(int)))
    print('best fixed',a[:,0].min(),'best switch',a[ok,1].min(),'max primal dual stat comp',a[ok,9:13].max(0))
    print('best switch cases')
    for k in np.argsort(a[:,1])[:4]:print(k,a[k,:9],desc(ids[k]))
    np.savez('models/'+tag+'.npz',source=f['source'],pool=source,reg=w.reg,I=ids,a=a,dz=shape,Z=w.Z)
    save('runs/'+tag+'.json',dict(reg=w.reg,sample=len(a),ok=int(ok.sum()),unresolved=int((~ok).sum()),
        schema=['fixed_dM','switch_dM','fixed_move_inf','switch_move_inf','min_fixed_mu','min_fixed_slack','initial_event_bits',
                'final_event_bits','steps','primal_inf','dual_inf','stationarity_inf','complementarity_inf','axis5','edge9','axis7','edge7',
                'refined','footprint_bits'],initial=np.bincount(a[:,6].astype(int)).tolist(),switched=np.bincount(a[ok,7].astype(int)).tolist(),
        max_residuals=a[ok,9:13].max(0).tolist(),minima=a[ok,:2].min(0).tolist(),
        predicted_negative=int((a[ok,1]<0.).sum()),nonnegative_fixed=int((a[:,0]>=0).sum()),elapsed=time.monotonic()-start))
if __name__=='__main__':compare(*sys.argv[1:])

