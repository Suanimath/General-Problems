"""Six glass positions, shifted two-sphere KKT envelopes and catalogue sublevel scan."""
from q4_sphere import *
def dualfront(s,dl,rm,rz,rms,settings):
    a=split3([0,1])
    b=split3([2,3,4,5])
    k=np.r_[a,18]
    m=s['M'][:23]
    u,v=dl[:2]
    raw=(u*u).sum(1)[:,None]+(v*v).sum(1)
    l,r=np.where(raw<rm*rm+1.e-10)
    base=len(l)
    Y=np.c_[u[l],v[r],np.ones(len(l))]
    best=np.full(len(Y),-np.inf)
    for alpha,beta in settings:
        F=s['Q']+alpha*np.diag(np.r_[np.ones(18),0.])+beta*m.T@m
        A=F[np.ix_(k,k)];B=F[np.ix_(b,k)];T=F[np.ix_(b,b)]
        if np.linalg.eigvalsh(T)[0]<=1.e-8:continue
        S=A-B.T@np.linalg.solve(T,B)
        val=(Y*(Y@S)).sum(1)-alpha*rm*rm-beta*rz*rz
        best=np.maximum(best,val)
        take=best<=rms*rms+1.e-9
        if not take.all():l,r,Y,best=l[take],r[take],Y[take],best[take]
    return l,r,best,base
def shifted(s,p0):
    T=np.eye(19);T[:6,-1]=p0
    return {**s,'Q':T.T@s['Q']@T,'M':s['M']@T,'slack':s['slack']@T,'mu':s['mu']@T}
dual2=settings+[(p,q)for p in (0,.0005,.001,.002,.003,.004,.005,.006,.008,.01,.012,.016,.025,.04)for q in (0,.0005,.001,.002,.003,.004,.005,.006,.008,.01,.012,.016,.025,.04)]
def profile():
    for tag in ['q4loc11','q4loc10','q4pmk11','q4psk11','q4loc12']:
        a=dict(np.load('models/'+tag+'.npz'))
        dl=catalog_deltas(a)
        s=setup(a)
        for rm,rz in [( .35,1.),(.5,1.25),(.65,1.50),(.8,2.),(1.,2.5)]:
            l,r,b,base=dualfront(s,dl,rm,rz,.169,dual2)
            print(tag,rm,rz,base,len(l),len(np.unique(l)),len(np.unique(r)),np.round(min(b,default=1.),5))
if __name__=='__main__'and len(sys.argv)==1:profile()
