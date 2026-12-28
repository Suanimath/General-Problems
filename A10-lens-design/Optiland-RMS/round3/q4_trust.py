"""Use the actual size of the second-order ray correction as a third trust region.

||a+b+c||² >= ||a||²+2<a,b+c>+(1-t)||b||² - (1/t-1)R²
when ||c||<=R and 0<t<1. The difference is the sum of a
nonnegative square and a nonnegative trust-region term.
"""
from q4_minor import *
def model(u,rk,t):
    Q=u['Q'];L=Q[:,1:19];r=Q[:,0]
    M=np.column_stack([u['M'],np.zeros(41)])
    B=np.column_stack([L,r]);A=B.T@B
    c=2*r@Q[:,19:]
    A[tri]+=c*.5;A[(tri[1],tri[0])]+=c*.5
    A[:18,:18]-=t*(L.T@L)
    A[-1,-1]-=(1./t-1.)*rk**2
    return dict(M=M,Q=A)
def probe(label,source='q4curv',rm='.64',rz='1.8',rk='.005',t='.09',rms='.16865',order='012543',work='2200000000'):
    u=dict(np.load('models/'+source+'.npz'));anchor=str(u['anchor'])
    a=dict(np.load('models/'+anchor+'.npz'))
    rm,rz,rk,t,rms=map(float,(rm,rz,rk,t,rms))
    s=model(u,rk,t)
    I,low,doc=search6(a,s,list(map(int,order)),rm,rz,rms,maxwork=int(work),settings=settings2)
    print(doc,flush=True)
    doc.update(rm=rm,rz=rz,rk=rk,t=t,rms=rms,work=int(work),anchor=anchor,source=source)
    if len(I):
        U=(h[I]-a['x'][25:].reshape(6,3)).reshape(-1,18)
        rows=[]
        for n in range(0,len(U),2000):
            y=U[n:n+2000]
            K=features(y)@u['Q'][:,19:].T
            J=y@u['Q'][:,1:19].T
            Y=u['Q'][:,0]+K+J
            P=((K+t*J)**2).sum(1)/t+(1./t-1.)*(rk**2-(K*K).sum(1))
            rows.append(np.stack([(K*K).sum(1),(Y*Y).sum(1),P],axis=1))
        k2,q,p=np.vstack(rows).T
        assert np.max(abs(q-p-low))<1.e-8
        feasible=k2<=rk**2+1.e-11
        take=feasible&(q<=rms**2+1e-8)
        doc.update(trusted=int(feasible.sum()),accepted=int(take.sum()),min_trusted=float(q[feasible].min(initial=1.)),
            min_any=float(q.min()),error=float(np.max(abs(q-p-low))))
        print(doc['trusted'],doc['accepted'],doc['min_trusted'],doc['min_any'])
        np.savez_compressed('models/'+label+'.npz',I=I,score=q,loss=p,correction_squared=k2,keep=take)
        for j in np.argsort(q)[:4]:print(q[j],np.sqrt(k2[j]),desc(I[j]))
    save('runs/'+label+'.json',doc)
if __name__=='__main__':probe(*sys.argv[1:])
