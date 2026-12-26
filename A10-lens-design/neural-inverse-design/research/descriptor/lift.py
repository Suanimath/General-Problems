"""DG17. Nonnegative catalog variance, eliminated analytically via lower hull.
No variance cost at any actual catalog assignment. QP solved by adding violated
facets. In the event of failure we reject a step rather than undercharge it.
"""
from cold import *
@lru_cache(maxsize=24)
def variance_faces(weights):
    w=np.array(weights)
    P=catalog()[0][unique()]@TRANSFORM.T*w
    off=P.mean(axis=0);P-=off
    hull=ConvexHull(np.c_[P,np.sum(P*P,axis=1)])
    a=hull.equations
    b=a[a[:,3]<-1.e-9]
    # phi(x)=max_i (A_i x+f_i) on the glass hull
    q=b/(-b[:,3:4])
    A=np.ascontiguousarray(q[:,:3]);f=np.ascontiguousarray(q[:,4])
    require(max(abs(np.max(P@A.T+f,axis=1)-np.sum(P*P,axis=1)))<1.e-9,'lift at atoms')
    return A,f,off
class Lift:
    def __init__(self,alpha=1.e-7,w=(1.,1.,1.)):
        self.alpha=alpha;self.w=np.array(w)
        self.A,self.f,self.off=variance_faces(tuple(w))
        self.nqp=0;self.nrequest=0;self.maxcuts=0;self.failed=0
    def coords(self,z):
        return (optics(z)@TRANSFORM.T)*self.w-self.off
    def variance(self,p):
        return np.maximum(0.,np.max(p@self.A.T+self.f,axis=1)-np.sum(p*p,axis=1))
    def value(self,z):return self.alpha*np.sum(self.variance(self.coords(z)))
    def model(self,z,P,step):
        p=self.coords(z);s=step[P.d:].reshape(6,3)*P.scale*self.w
        return self.alpha*(np.sum(self.variance(p+s))+np.sum(s*s))
    def stats(self):
        return dict(alpha=self.alpha,w=self.w,requested=self.nrequest,solves=self.nqp,maxcuts=self.maxcuts,failed=self.failed)
    def step(self,z,P,Q,g,v,B,h,rho):
        self.nrequest+=1
        n=len(g);d=P.d;m=len(h)
        p=self.coords(z);c=np.sum(p*p,axis=1)
        scale=P.scale*self.w
        # t >= phi(p+s)-|p|^2 - 2 p.s, where s is in scaled material coordinates.
        # Diagonal on t enforces positive definiteness. It is a nonnegative
        # O(1e-5) perturbation on the epigraph, not used in acceptance.
        H=np.zeros((n+7,n+7));H[:n,:n]=Q;H[n,n]=rho*rho
        H[n+1:,n+1:]=np.eye(6)*self.alpha*1.e-6
        q=np.r_[-g,0.,np.full(6,-.5*self.alpha)]
        base=len(v)+m
        A=np.zeros((base,n+7));A[:len(v),:n]=P.C.T;A[len(v):,:n]=B;A[len(v):,n]=1.
        rhs=np.r_[v,-h]
        sets=set()
        t=np.full(6,-1.)
        s=np.zeros((6,3))
        for _ in range(36):
            u=(p+s)@self.A.T+self.f
            idx=np.argmax(u,axis=1)
            gap=u[np.arange(6),idx]-c-2.*np.sum(p*s,axis=1)-t
            if max(gap)<1.e-7:return y[:n]
            add=[(j,k) for j,k in enumerate(idx) if gap[j]>1.e-8 and (j,k) not in sets]
            if not add:break
            sets.update(add)
            i=np.array([e[0] for e in add])
            a=self.A[idx[i]]
            D=np.zeros((len(i),n+7))
            D[np.arange(len(i)),n+1+i]=1.
            D[np.arange(len(i))[:,None],d+3*i[:,None]+np.arange(3)]=(2.*p[i]-a)*scale
            A=np.vstack([A,D]);rhs=np.r_[rhs,np.sum(p[i]*a,axis=1)+self.f[idx[i]]-c[i]]
            self.nqp+=1
            self.maxcuts=max(self.maxcuts,len(sets))
            y=quadprog.solve_qp(H,q,A.T,rhs)[0]
            t=y[n+1:];s=y[d:n].reshape(6,3)*scale
        self.failed+=1
        raise ValueError('variance cuts stalled')
def lift_local(L,v,alpha,weights=(1.,1.,1.),steps=36,which='6b',mu=.0017,scale=.5):
    w=Lift(alpha,weights)
    a=run_local(L,v,steps,which,relaxed=True,mu=mu,correction=True,material_scale=scale,tag='lift',lift=w)
    return a.get('z',v) if a else v
def test():
    root=DATA/'DG17';guard=Guard(root)
    weights=[(1.,1.,1.),(1.,.15,.15),(.2,.4,1.)]
    for j,source in enumerate([0,6,34,1]):
        a=read(DATA/f'DG14/trial_{source}.json')
        for i,(w,alpha) in enumerate(product(weights,[.025,.08,.25,.8,2.,6.])):
            k=j*18+i;file=root/f'trial_{k}.json'
            if file.exists():continue
            L=Bench(Cap(76000,48000,5.),guard,beta=a['beta'],shop=a['shop'])
            v=np.array(a['relaxed'])
            t=lift_local(L,v,alpha*1.e-6,w,45,mu=.0015)
            strategy(L,t,rounds=5,steps=27,firstn=42)
            b=L.finish()
            V=Lift(1.,w)
            b.update(alpha=alpha,w=w,source=source,start=v,relaxed=t,before=V.value(v),after=V.value(t))
            save(file,b);guard.tick(k+1,72)
            print(k,round(b['before'],2),round(b['after'],3),b['ledger'][0]['spent']['cost']['lift']['solves'],end=' ')
            show(source,b)
    export(root)
if __name__=='__main__':test()
