"""Aimed-ray Gauss-Newton with one residual chord and profiled hinge QPs.
The reference C++ implementation and the CUDA version share the same scalar
subproblem. This is a search proposal, never a bound on the actual lens.
"""
from d4_native import *
from pathlib import Path
import hashlib,ctypes as ct,time,os,json,sys,subprocess
def core():
    q=Path('d4_native.cpp').read_text().split('struct Buffer {')[0]
    return q+'\n'+Path('d5_secant.h').read_text()+'\n'
def qpsource():
    return core()+r"""
extern "C" void curve_test5(const double *arr,int n,double *ans,double h){
    for(int row=0;row<n;row++){
        const double*v=arr+row*343;
        const double (*H)[NZ]=reinterpret_cast<const double(*)[NZ]>(v);
        const double *g=v+64,*A=g+8,*sl=A+NC*NZ,*e=sl+NC,*b=e+8,*c=b+8,*z=c+NC;
        Record5 out; Curve5 problem;
        problem.setup(H,g,A,sl,e,b,c,z[0],z[1],z[2],z[3],int(z[4]));
        bool ok=problem.follow(-h,h,out,192);
        double *q=ans+18*row;
        for(int i=0;i<NZ;i++)q[i]=out.v[i];
        q[8]=ok;q[9]=out.val;q[10]=out.where;q[11]=out.mult;q[12]=out.mask;
        q[13]=out.regions;q[14]=out.solves;q[15]=out.degree;q[16]=out.status;q[17]=out.changes;
    }
}
}
"""
# 64+8+200+25+8+8+25+5 = 343
def compile5(tag,src):
    out=Path('runs/d5_'+tag+'_'+hashlib.sha256(src.encode()).hexdigest()[:14]+'.so')
    if not out.exists():
        tmp=out.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-fno-fast-math','-ffp-contract=off','-fPIC','-shared','-x','c++','-','-o',str(tmp)],input=src.encode(),check=True)
        tmp.replace(out)
    return ct.CDLL(str(out))
def qpcheck(tag='d5_chordtest',size='1800',seed='19478'):
    t=time.monotonic()
    import scipy.optimize as so
    rng=np.random.default_rng(int(seed));num=int(size);n=8;k=25;m=18
    # Scale the slacks and their Jacobian by the exact production weights.
    wt=Path('d4_native.cpp').read_text().split('double weight[NC]={')[1].split('};')[0]
    W=np.array(list(map(float,wt.split(','))))
    J=rng.normal(size=(num,m,n));Y=rng.normal(size=(num,m))
    R=rng.normal(size=(num,m))*.6;A=rng.normal(size=(num,k,n))*.93
    C=rng.normal(size=(num,k))*.26;S=rng.normal(size=(num,k))*.43+.37
    E=rng.normal(size=(num,n));E/=np.linalg.norm(E,axis=1,keepdims=True)
    mu=10**rng.uniform(-.3,1.,num);lm=10**rng.uniform(-3.,0.,num)
    S[:num//4]=5.;A[:num//4]=0.;C[:num//4]=0.
    H=J.transpose(0,2,1)@J;g=np.einsum('nji,nj->ni',J,Y);gb=np.einsum('nji,nj->ni',J,R)
    tab=np.ascontiguousarray(np.column_stack([H.reshape(num,-1),g,(A/W[None,:,None]).reshape(num,-1),S/W,
      E,gb,C/W,(Y*R).sum(1),(R*R).sum(1),mu,lm,np.full(num,n)]))
    assert tab.shape==(num,343)
    out=np.zeros((num,18));q=qpsource()
    lib=compile5('chq',q);fun=lib.curve_test5
    fun.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_double];fun.restype=None
    cap=1.64
    fun(tab.ctypes.data,num,out.ctypes.data,cap)
    x=out[:,:8];tt=out[:,10]
    ok=out[:,8]>0
    v=Y+np.einsum('nmi,ni->nm',J,x)+R*tt[:,None]**2
    l=S+np.einsum('nki,ni->nk',A,x)+C*tt[:,None]**2
    d=np.minimum(l,0.)*mu[:,None]
    value=(v*v-Y*Y).sum(1)+(d*d).sum(1)+lm**2*(x*x).sum(1)
    err=np.max(abs(value[ok]-out[ok,9]))
    kkt=np.einsum('nmi,nm->ni',J,v)+np.einsum('nki,nk->ni',A,d)*mu[:,None]+lm[:,None]**2*x
    scale=2.*tt*((v*R).sum(1)+mu*(d*C).sum(1))
    grad=kkt+scale[:,None]*E
    grad-=np.where(abs(tt)>cap-1.e-8,np.minimum(0.,np.sign(tt)*(E*grad).sum(1))*np.sign(tt),0.)[:,None]*E
    err2=np.linalg.norm(grad[ok],axis=1)
    print('tests',num,'complete',sum(ok),'value check',err,'projected KKT',np.quantile(err2,[.5,.95,1.]),flush=True)
    assert err<1.e-7 and err2.max()<1.e-5 and np.mean(ok)>.95
    tests=[]
    for j in np.unique(np.r_[0,np.flatnonzero(ok)[::max(num//42,1)],np.argmax(out[:,13])]):
        if not ok[j]:continue
        def eval2(z):
            u=E[j]@z
            y=Y[j]+J[j]@z+R[j]*u*u
            b=np.minimum(S[j]+A[j]@z+C[j]*u*u,0.)*mu[j]
            f=y@y+b@b+lm[j]**2*(z@z)-Y[j]@Y[j]
            v=J[j].T@y+mu[j]*A[j].T@b+lm[j]**2*z+2*u*(R[j]@y+mu[j]*(b@C[j]))*E[j]
            return f,2*v
        base=x[j]
        cons=so.LinearConstraint(E[j],-cap,cap)
        fit=[]
        for r in (base,np.zeros(n),-1.3*E[j],1.3*E[j],rng.normal(size=n)*.4):
            q0=so.minimize(eval2,r,jac=True,constraints=cons,method='SLSQP',options=dict(ftol=1.e-12,maxiter=120))
            if abs(E[j]@q0.x)<=cap+1.e-7:fit.append(float(q0.fun))
        delta=min(fit)-out[j,9]
        assert delta> -1.e-7,(j,delta)
        tests.append([int(j),delta,float(out[j,9]),int(out[j,13])])
    rep=dict(seed=int(seed),tests=num,complete=int(sum(ok)),failures=int(sum(~ok)),worst=float(err),
         max_projected_gradient=float(err2.max()),regions=np.quantile(out[ok,13],[0,.5,.95,1.]).tolist(),
         factorizations=np.quantile(out[ok,14],[0,.5,.95,1.]).tolist(),scipy=tests,
         signature=hashlib.sha256(q.encode()).hexdigest(),elapsed=time.monotonic()-t)
    Path('runs/'+tag+'.json').write_text(json.dumps(rep,indent=1)+'\n')
    print('independent local comparisons',len(tests),'worst',min(x[1]for x in tests),flush=True)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
