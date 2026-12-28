"""Spherical Lagrange multipliers for lower bounds on the profiled catalogue problem."""
from q4_envelope import *
def split3(slot):
    return np.concatenate([np.arange(3*i,3*i+3)for i in slot]).astype(int)
def dual_packets(s,order,settings):
    m=s['M'][:23]
    y=[a for a in range(6)if a not in order]
    a=split3(order)
    # The first two positions are held fixed in the same anchor.
    z=split3([l for l in y if l>=2])
    k=np.r_[a,18]
    out=[]
    for alpha,beta in settings:
        P=s['Q']+alpha*np.diag(np.r_[np.ones(18),0.])+beta*m.T@m
        A=P[np.ix_(k,k)];B=P[np.ix_(z,k)];T=P[np.ix_(z,z)]
        if len(z)and np.linalg.eigvalsh(T)[0]<=1.e-8:continue
        S=A-B.T@np.linalg.solve(T,B)
        out.append((alpha,beta,(S+S.T)/2))
    return out
def eval2(dl,j,k,Q):
    x=dl[j];y=dl[k]
    a=(x*(x@Q[:3,:3]+2*Q[-1,:3])).sum(1)+Q[-1,-1]
    b=(y*(y@Q[3:6,3:6]+2*Q[-1,3:6])).sum(1)
    return ((2*x@Q[:3,3:6])@y.T)+a[:,None]+b
def bounds2(s,dl,j,k,rm,rz,rms,settings):
    target=rms**2
    sc=dual_packets(s,[j,k],settings)
    v=dl[j];w=dl[k]
    raw=(v*v).sum(1)[:,None]+(w*w).sum(1)
    l,r=np.where(raw<rm*rm+1.e-10)
    best=np.full(len(l),-np.inf)
    for alpha,beta,Q in sc:
        if not len(l):break
        if len(l)>240000:p=eval2(dl,j,k,Q)[l,r]
        else:
            delta=np.c_[v[l],w[r],np.ones(len(l))]
            p=((delta@Q)*delta).sum(1)
        best=np.maximum(best,p-alpha*rm*rm-beta*rz*rz)
        take=best<=target+1.e-9
        l,r,best=l[take],r[take],best[take]
    return l,r,best

settings=[(0.,0.),(.0003,0.),(0.,.0002),(.002,0.),(0.,.002),(.01,0.),(0.,.01),(.0005,.0005),(.005,.005),(.01,.05),(.05,.01)]
def sizes(anchor='q4high',extra='0',rm='.48',rz='1.25',rms='.170',reg='0'):
    a=dict(np.load('models/'+anchor+'.npz'));d=catalog_deltas(a)
    s=setup(a,float(reg),[(),(21,),(22,),(21,22)][int(extra)])
    print(rm,rz,rms,reg,extra,s['minshape'])
    for j,k in combinations(range(2,6),2):
        l,r,v=bounds2(s,d,j,k,float(rm),float(rz),float(rms),settings)
        print('bounds',j,k,len(l),len(np.unique(l)),len(np.unique(r)),float(min(v,default=np.inf)))
if __name__=='__main__':
    if len(sys.argv)==1:
        for rm,rz in [(.3,1.),(.65,1.8),(1.2,2.4)]:
            sizes(rm=rm,rz=rz)
    else:sizes(*sys.argv[1:])
