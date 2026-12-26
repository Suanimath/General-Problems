"""DG25. Complete the transfer-preserving starting repair and test the image derivative."""
from restore_dg import *
from scipy.optimize import linprog
from collections import Counter

def choices(z,allow_glass):
    yield z,0
    yield from ((v,i+1) for i,v in enumerate(alternatives(z)))
    g=np.argmin(np.linalg.norm(optics(z)[:,None]-catalog()[0][None,:,:],axis=2),axis=1)
    for i,(s,m) in enumerate([([.78,.31],[.85,-.65]),([.82,.36],[1.60,-.65]),
                              ([.78,.31],[.1,-.1]),([.8,.42],[1.2,-1.35])]):
        try:yield group_inverse(z,g,m,s),i+4
        except ArithmeticError:pass
    if not allow_glass:return
    # At fixed transfer a singlet has no residual shape degree of freedom.
    # Reassign one or both to a high-index catalog glass, preserving the matrix.
    g=g.copy()
    hi=np.argmax(catalog()[0][:,0])
    for i,p in enumerate([5,0]):
        g[p]=hi
        try:yield group_inverse(z,g,[.85,-.65],[.78,.31]),8+i
        except ArithmeticError:pass

def restore(L,z,allow_glass=True,which='5c'):
    e=samples(which,5)
    for u,j in choices(z,allow_glass):
        if not inside(unpack(u,True)):continue
        if can_trace(L,u,e):
            L.log[-1]['accepted_proposal']=j
            return u
    return None

def preflight():
    root=DATA/'DG25';guard=Guard(root)
    records=[]
    for j in range(384):
        s=generate_gauss(26122623,j,pool=45 if j<12 else 107)
        z=s['z']
        L=Bench(Cap(1950,0,2.),guard)
        v=restore(L,z)
        error=max(abs((matrices(v)-matrices(z)).ravel())) if v is not None else None
        records.append(dict(index=j,checks=len(L.log),issue=[r['issue'] for r in L.log],
                 proposal=L.log[-1].get('accepted_proposal'),cost=L.checkpoint(),error=error,success=v is not None))
        if j%64==63:save(root/'starts.json',records)
        guard.tick(j+1,384)
    save(root/'starts.json',records)
    print(Counter(r['proposal'] for r in records),'max matrix error',max(r['error'] for r in records if r['success']))
def numerical():
    root=DATA/'DG25';guard=Guard(root)
    out=[];rng=np.random.default_rng(26122625)
    z=np.array(read(DATA/'DG20/trial_65.json')['full_grid']['z'])
    L=Image(Cap(),guard,lat=.6)
    e=samples('5c')
    def centroid(z,grad=True):
        a,h,_=e.real(z,grad)
        v=view(a,e,L.beta,L)
        _,p=e.polychromatic(a)
        q=L.lat/9.*np.sum(lateral(np.array(p['centroid'])[:,:,1])**2)
        require(abs(v[-6:,0]@v[-6:,0]-q)<1.e-16,'training and ranking')
        return v
    u=centroid(z)
    for j in range(24):
        a=rng.normal(size=len(z));a[19:]*=.012;a[10:19]*=2.
        t=1.e-5
        d=(centroid(z+t*a,False)[:,0]-centroid(z-t*a,False)[:,0])/(2.*t)
        error=np.linalg.norm(u[-6:,1:]@a-d[-6:])/np.linalg.norm(d[-6:])
        w=Lift(1.,[(1.,1.,1.),(1.,.15,.15),(.2,.4,1.)][j%3])
        P=(catalog()[0][unique()]@TRANSFORM.T)*w.w-w.off
        atom=np.max(w.variance(P))
        sel=rng.choice(len(P),5,replace=False)
        point=rng.dirichlet(np.ones(5))@P[sel]
        cost=np.sum((P-point)**2,axis=1)
        b=linprog(cost,A_eq=np.c_[P,np.ones(len(P))].T,b_eq=np.r_[point,1.],method='highs-ds',
                  options={'dual_feasibility_tolerance':1.e-9,'primal_feasibility_tolerance':1.e-9})
        require(b.success,'LP')
        q=w.variance(point[None,:])[0]
        out.append(dict(i=j,atom=atom,lp=b.fun,hull=q,delta=abs(q-b.fun),derivative_error=error))
        guard.tick(j+1,24)
    save(root/'numerical.json',out)
    print('max errors',*[max(t[s] for t in out) for s in ('atom','delta','derivative_error')])
if __name__=='__main__':preflight();numerical()
