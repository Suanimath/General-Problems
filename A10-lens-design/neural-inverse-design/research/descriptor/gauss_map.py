"""DG23. Independent starting prescriptions via exact paraxial group invariance.
Surface coordinates omit the fixed aperture, including the two cement interfaces.
"""
from matched import *
GROUPS_DG=((0,1),(2,3,4),(5,6,7),(8,9))
def matrices(z):
    n=full_indices(z)[0]
    powers=np.diff(np.r_[1.,n])[CURVED]*z[:10]*.01
    ell=(thickness(z)/n)[CURVED]
    a=[]
    for group in GROUPS_DG:
        R=np.eye(2)
        for s in group:
            R[1]-=powers[s]*R[0]
            if s!=group[-1]:R[0]+=ell[s]*R[1]
        a.append(R)
    return np.array(a)
def group_inverse(zref,g,middle=None,split=None):
    """Reconstruct four group matrices, using d as fraction of B in doublets."""
    M=matrices(zref)
    w=zref.copy()
    w[19:]=catalog()[0][g].T.ravel()
    n=full_indices(w)[0];k=np.diff(np.r_[1.,n])[CURVED]
    ref=full_indices(zref)[0]
    B0=(thickness(zref)/ref)[CURVED]
    if middle is None:middle=zref[[3,6]]
    if split is None:split=B0[[2,5]]/M[[1,2],0,1]
    for i,group in enumerate(GROUPS_DG):
        l,r=group[0],group[-1]
        a,b,c,d=M[i].ravel()
        require(abs(b)>1.e-7,'singular group')
        if len(group)==3:
            j=i-1;w[l+1]=middle[j]
            P=middle[j]*.01*k[l+1]
            u=b*split[j]
            require(abs(1.-u*P)>1.e-6,'singular reduced thickness')
            v=(b-u)/(1.-u*P)
            w[DI[CURVED[l]]]=u*n[CURVED[l]]
            w[DI[CURVED[l+1]]]=v*n[CURVED[l+1]]
            pl=(1.-v*P-a)/b
            pr=(1.-u*P-d)/b
        else:
            w[DI[CURVED[l]]]=b*n[CURVED[l]]
            pl=(1.-a)/b;pr=(1.-d)/b
        w[l]=100.*pl/k[l]
        w[r]=100.*pr/k[r]
    require(np.max(abs(matrices(w)-M))<1.e-9,'group transfer')
    return w
def generate_gauss(seed,j,spec=CODE_F,pool=45):
    rng=np.random.default_rng([seed,j])
    sign=rng.choice([-1,1],size=2)
    z,g=templ(sign,True)
    picks=np.array(prefixes(z,pool,'mahal',keep=g))
    for tries in range(100):
        ids=picks[np.arange(6),rng.integers(0,pool,6)]
        middle=sign*rng.uniform(.1,2.35,2)
        split=rng.uniform([.38,.18],[.85,.78])
        w=group_inverse(z,ids,middle,split)
        if not inside(unpack(w,True)) or max(abs(w[:10]))>6.2:continue
        actual(w,ids)
        e=np.abs(np.array(parax(w))-np.array(parax(z)))
        require(max(e)<1.e-9,'Gaussian invariance')
        return dict(z=w,ids=ids,sign=sign,f=spec,seed=seed,index=j,mode='gaussian',
                    pool=pool,middle=middle,split=split,attempts=tries+1,error=e)
    raise ArithmeticError('initialization')
def pilot():
    root=DATA/'DG23';guard=Guard(root)
    configs=[('cold',{}),('race',{}),('elastic',{'alpha':.08}),
             ('race',dict(alpha=.08,unlock=(1,2,3,4,5,6,8,9),steps=85)),
             ('race',dict(alpha=.08,beta=.0,lat=.0,start_beta=.0,steps=85))]
    cap=Cap(72000,49000,2.)
    for j in range(24):
        s=generate_gauss(26122623,j,pool=45 if j<12 else 107)
        for k,(mode,settings) in enumerate(configs):
            i=j*len(configs)+k;p=root/f'trial_{i}.json'
            if p.exists():continue
            t=simple(s['z'],s['f'],guard,cap,mode,**settings)
            t.update(method=mode,start=s['z'],draw=s,config=settings)
            save(p,t);show((j,k,mode),t);guard.tick(i+1,24*len(configs))
    export(root)
if __name__=='__main__':pilot()
