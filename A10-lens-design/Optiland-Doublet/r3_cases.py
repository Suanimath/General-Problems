"""Compare conditioned polynomial ranges with the exact coefficient charts
of residual material branches before spending further interval work."""
from r3_spectrum import *
from base import measure,evalcpu,names,NC,save


def optics(geom,f,ids,level=3):
    c,t,g,u=geom
    z=np.array([float(w/f)*100 for w in c[:3]]+[float(q*f)/10. for q in (t,g,u)]+[0.,.5,float(f-100)])
    w=evalcpu(z,ids,10,k=level,eps=0.)[0][:-NC]
    z[6]+=10.
    b=evalcpu(z,ids,10,k=level,eps=0.)[0][:-NC]-w
    if b@b<=0:return 1.e6,1.,z
    z[6]=-10*(b@w)/(b@b)
    r,a,p=measure(z,ids,10,k=level,eps=0.)
    return float(r),float(a),z


def sample(key,prev):
    src=np.load('runs/r3'+key+prev+'.npz')
    pairs,ix,count=np.unique(src['pairs'],axis=0,return_counts=True,return_inverse=True)
    v=src['boxes']
    N=len(pairs);lo=np.ones(N);hi=np.zeros(N)
    np.minimum.at(lo,ix.ravel(),v[:,0]);np.maximum.at(hi,ix.ravel(),v[:,1])
    _,_,A,F,f=target(Q(0) if key=='actual' else Q(1))
    top=np.argsort(-count)
    print('cases',len(v),N)
    for j in top[:10]:
        p=pairs[j]
        if np.all(p==np.load('runs/r3_actual_inputs.npz')['ref']):continue
        ids=unique[p]
        n,m=[list(map(Q,G[v]))for v in ids]
        co=make(n,m,A,F)
        z=Q(float((lo[j]+hi[j])*.5))
        geom=evaluate(co,z)
        assert check(geom,n,m)==(tuple(A),tuple(F))
        lengths=[float(t*f) for t in geom[1:]]
        lens=[float(f/c) for c in geom[0]]
        rms,vio,z0=optics(geom,f,ids)
        print([names[u]for u in ids],count[j],np.round(lens+lengths,5),'rms',round(rms,4),'vio',round(vio,6))
    return pairs


if __name__=='__main__':sample(sys.argv[1],sys.argv[2])
