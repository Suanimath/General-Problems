"""LD01d: verify half-Gauss coordinates and the order of the neglected
interaction. No search, no selection of new prescriptions.
"""
from half_map import *
from quality_dg import point
from kernel import rows,trace

def identities(seed,n):
    rng=np.random.default_rng(seed)
    u=rng.uniform(.4,.9,n);v=rng.uniform(.06,.62,n)
    H=symmetric(u,v)
    t=rng.uniform([-.55,1.,-1.5,1.,.6,1.],[1.8,4.,1.5,15.,13.,14.],size=(n,6))
    a,b=(factor(H,t,catalog_planes(rng.integers(0,120,size=(n,3))))for _ in range(2))
    m=para(a,b)
    A0=np.max(abs(matrix(a)-H));B0=np.max(abs(matrix(b)-H))
    f=-1./m[:,2];z=join(a,b,m[:,0]*f)
    d=np.max(abs(half(z)-a));r=np.max(abs(half(z,True)-b))
    error=[A0,B0,d,r,max(abs(f-CODE_F)),max(abs(m[:,0]-v))]
    # Physical bounds are a separate filter from this algebra test.
    require(max(error)<1.e-8,'reconstruction')
    return dict(seed=seed,count=n,error=error,box=int(np.sum(allowed(a)&allowed(b,True))))

def roundtrip():
    defects=[]
    for k,v in read(DATA/'DG32/subset.json').items():
        z,_=point(v)
        a,b=half(z),half(z,True)
        t=join(*[factor(matrix(x),variables(x),x[9:])for x in (a,b)],z[18])
        defects.append(float(np.max(abs(t-z))))
    require(max(defects)<1.e-10,'real prescription roundtrip')
    return defects

@lru_cache(maxsize=32)
def family(eps):
    a=np.arange(16)*np.pi/8.
    p=np.c_[np.sin(a),np.cos(a)]
    xy=np.r_[np.zeros((1,2)),p,p*.6]
    angle=np.rad2deg(np.arctan(eps*np.tan(np.deg2rad([0.,9.8,14.]))))
    return rows(angle,xy)

def interaction(x,y,z,w,s,sizes,line,dispersion):
    effects=[];norms=[]
    for eps in sizes:
        blocks=[]
        for a,b in [(x,y),(x,w),(z,y),(z,w)]:
            q=join(a,b,s)
            if line and dispersion!=1.:
                q[25:]=np.tile(q[19:25],2)+dispersion*(q[25:]-np.tile(q[19:25],2))
            val=trace(q,family(eps),line,False,EPD*eps)[0][...,0].reshape(3,-1,2)
            blocks.append(val[:,1:]-val[:,:1])
        def rms(r):return np.sqrt(np.mean(np.sum(r*r,axis=-1)))
        effects.append(rms((blocks[0]-blocks[1])-(blocks[2]-blocks[3])))
        norms.append(rms(blocks[3]-blocks[0]))
    ratio=np.log(np.array(effects[:-1])/np.array(effects[1:]))/np.log(sizes[:-1]/sizes[1:])
    return dict(effects=effects,slope=ratio,perturbation=norms)

def one(v,idx,guard):
    x,g=point(v)
    a,b=half(x),half(x,True)
    rng=np.random.default_rng([26122602,idx])
    # Deliberately mix material contrasts. This impulse tests the derivative
    # order, so material triples may be interior hull points, not candidates.
    n1,n2=catalog_planes(rng.integers(0,120,size=(2,3)))
    na=.65*a[9:]+.35*n1;nb=.65*b[9:]+.35*n2
    A,B=refit(a,na),refit(b,nb)
    unc=[np.r_[a[:9],na],np.r_[b[:9],nb]]
    grid=np.array([.6,.42,.30,.21,.15,.105])
    out=[]
    for group,(u,w) in enumerate(((A,B),unc)):
        for l in ([0,1,2] if not group else [0]):
            d=interaction(a,b,u,w,x[18],grid,l,1.)
            out.append(dict(line=l,transport=not group,**d));guard.tick(0,1)
    return dict(n1=n1,n2=n2,sizes=grid,records=out,
              max_transfer_error=max(np.max(abs(matrix(A)-matrix(a))),np.max(abs(matrix(B)-matrix(b)))))

def main():
    root=DATA/'LD01d';guard=Guard(root)
    dest=root/'algebra.json'
    if not dest.exists():save(dest,dict(symmetry=identities(26122600,4096),roundtrip=roundtrip()))
    out=[]
    for i,(key,v)in enumerate(read(DATA/'DG32/subset.json').items()):
        dest=root/f'{key}.json'
        if not dest.exists():save(dest,one(v,i,guard))
        out.append(read(dest))
    print(read(root/'algebra.json')['symmetry'])
    for k in range(4):
        d=[x['records'][k]for x in out]
        print(k,np.round(np.median([x['slope']for x in d],axis=0),4),np.median([x['effects'][0]for x in d]))
    guard.tick(16,16,True)
if __name__=='__main__':main()

