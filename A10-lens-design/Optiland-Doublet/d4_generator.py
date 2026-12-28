"""Generate expansion branches by cancelling first-order focal colour.
Equations are seeds, never feasibility eliminators for the entire design
space. Test exact Snell, aberration diversity and the signed thick powers.
"""
from d4_colour import *

def abcd(cv,t,g,d,n,m):
    a,b,c,e=1.,0.,0.,1.
    for v,w in zip((cv[0]*(n-1.),-cv[1]*(n-1.),cv[2]*(m-1.),-cv[3]*(m-1.)),(t/n,g,d/m,0.)):
        c=c-v*a;e=e-v*b
        a=a+w*c;b=b+w*e
    return a,b,c,e

def features(h,u,A,t,g,d,f,L):
    cv,v=focus(h,u,A,t,g,d,f,L)
    n,m=L[:,0,1],L[:,1,1]
    B=h+g*u
    # Geometric penalties affect ranking only. Do not infer feasibility.
    hmin=6.25
    pet=(cv[0]-cv[1])*(n-1.)/n+(cv[2]-cv[3])*(m-1.)/m
    kc=np.column_stack(cv)
    R=6.25*np.maximum(1.,np.maximum(abs(h),abs(B)))
    penalty=np.square(np.maximum(0.,np.max(abs(kc),1)*R-.88))
    def sagit(k,y):return k*y*y/(1.+np.sqrt(np.maximum(0.,1.-(k*y)**2)))
    gap=g+sagit(cv[2],R)-sagit(cv[1],R)
    et1=t+sagit(cv[1],R)-sagit(cv[0],R)
    et2=d+sagit(cv[3],R)-sagit(cv[2],R)
    bad=penalty*12.+.02*(np.maximum(-gap,0.)**2+np.maximum(1.-et1,0.)**2+np.maximum(1.-et2,0.)**2)
    # Actual primary and secondary spectra in the paraxial image.
    Z=[abcd(cv,t,g,d,L[:,0,k],L[:,1,k])for k in range(3)]
    X,Y,U,VV=map(np.stack,zip(*Z))
    z=-np.sum(X*U,0)/np.sum(U*U,0)
    t1=(X+z*U)
    lateral=Y+z*VV
    # ideal front stop. RMS over three fields, two off-axis displacements,
    # one common image, and one centroid per field across F/d/C.
    ERR=(np.mean(t1**2,0)*(6.25**2*.5)+np.var(lateral,axis=0)*.001143)/.0004

    # Finite axial sine error and marginal mismatch probe.  These can
    # trade against defocus, so they are used with several weights.
    y=R*.0+6.25;w=y*0.;q=1.
    for c,a,b,tau in zip(cv,(1.,n,1.,m),(n,1.,m,1.),(t,g,d,f*A)):
        delta=q-c*y*w;disc=delta*delta-c*c*y*y
        ca=np.sqrt(np.maximum(0.,disc));eta=a/b
        ct2=1.-eta**2*(1.-disc)
        bad+=50.*(np.maximum(.01-disc,0.)+np.maximum(.01-ct2,0.))
        step=c*y*y/np.maximum(1.e-4,ca+delta)
        y=y+step*w
        jump=np.sqrt(np.maximum(0.,ct2))-eta*ca
        w=w*eta-jump*c*y
        dz=step*q
        q=q*eta+jump*(1.-c*dz)
        y=y+(tau-dz)*w/np.maximum(q,.1)
    spherical=np.minimum(1.e6,(y/.08)**2)
    coma=np.minimum(1.e5,((w*f/6.25+1.)*80.)**2)
    curve=np.minimum((pet*48.)**2,100.)
    return ERR,bad,spherical,coma,curve

def sample(j,seq,seed,branch,limit):
    # One nearly uniform pass over ordered material pairs per cycle.
    M=len(unique);total=M*M
    rng=np.random.default_rng([int(seed),j,int(seq[0])])
    k=(seq*(1177 if np.gcd(total,1177)==1 else total-1)+int(seed))%total
    p=np.column_stack((unique[k//M],unique[k%M]))
    L=G[p];n=len(k)
    anchor=j%6
    q=rng.random((7,n))
    if anchor in (0,3):
        if branch=='expand':
            z=np.load('models/d4anchor.npz')['z'][0];i=load('r3limit')[1]
        else:z,i,_=load('r3limit')
        x,u,a,w,b,v,F=unpack(z,G[i])
        h=x+.21*(q[0]-.5)
        A=(max(a,1.001)+.12*q[1]**2)if branch=='expand'else a+.12*(q[1]-.5)
        t=w*np.exp(.85*(q[2]-.5));g=b*np.exp(1.6*(q[3]-.5));d=v*np.exp(.85*(q[4]-.5))
    else:

        t=2.09+190.*q[2]**1.6;g=.03+60.*q[3]**3;d=2.09+146.*q[4]**1.65
        h=np.clip(1.+t*(q[0]-.55)*.0105,.16,2.4)
        A=(1.0008+1.24*q[1]**2)if branch=='expand'else .606+.39*q[1]
        if anchor in (2,5):
            # Geometries with inward or outward divergence, including
            # negative first radii. No tangent plane if the sag is negative.
            h=1.+t*(q[0]-.18)*.006
            if branch=='expand':A=np.maximum(1.001,h+.52*q[1]-.13)
    f=99.01+1.9899*q[5]
    f[q[5]>.61]=100.99998
    retention=[]
    small,large,D=roots(h,A,t,g,d,f,L)
    for r,u in enumerate([small,large]):
        valid=(D>0.)&(p[:,0]!=p[:,1])&(abs(u)<.18)&(abs(h+g*u)>.15)&np.isfinite(u)
        if not np.any(valid):continue
        args=[v[valid] for v in (h,u,A,t,g,d,f,L)]
        # Keep some linearized and some exactly re-centred axial roots.
        if j%3!=2:
            args[1]=tune(*args,count=2,aim=.09*(q[6,valid]*2.-1.))
        y=fixed(*args);Q=p[valid]
        E,T,S,H,J=features(*args)
        cases=[E+T+.04*S+.03*H+.11*J,E+T+.25*S+.10*H+.5*J,
               .11*E+T+S+H+.25*J,E+.5*T+.5*J,E+.1*T+.001*H+.0006*S]
        for a in [False,True]:
            pick=np.flatnonzero((V[Q[:,0]]>V[Q[:,1]])==a)
            if not len(pick):continue
            for b,M in enumerate(cases):
                count=min(limit,len(pick))
                vals=M[pick]
                idx=pick[np.argpartition(vals,count-1)[:count]]
                retention.append((Q[idx],y[idx],np.column_stack([M[idx],np.full(count,4*b+2*int(a)+r),args[2][idx]])))
    return retention


def generate(tag,start='0',count='3',seed='83723',branch='expand',quota='66',block='64000'):
    t=time.monotonic()
    K=int(quota);M=len(unique)**2
    answers=[]
    np.seterr(invalid='ignore',divide='ignore')
    for j in range(int(start),int(start)+int(count)):
        pieces=[]
        for l in range(0,M,int(block)):
            pieces.extend(sample(j,np.arange(l,min(M,l+int(block))),int(seed),branch,K))
        B,X,rank=map(np.vstack,zip(*pieces))
        used=set();picked=[]
        for q in np.unique(rank[:,1]):
            ids=np.flatnonzero(rank[:,1]==q);ids=ids[np.argsort(rank[ids,0])]
            cnt=0
            for l in ids:
                key=tuple(B[l])
                if key in used:continue
                picked.append(l);cnt+=1;used.add(key)
                if cnt>=K:break
        ids=np.asarray(picked)
        answers.append((B[ids],X[ids],rank[ids]))
        print('generator',tag,j,len(ids),np.quantile(rank[ids,0],[0,.25,.5]),time.monotonic()-t,flush=True)
    I,X,rank=map(np.vstack,zip(*answers))
    np.savez('models/'+tag+'.npz',I=I,z=X,rank=rank,seed=int(seed),cycles=int(count),start=int(start),branch=branch)
    P.joinpath(tag+'_launch.json').write_text(json.dumps(dict(count=int(count),seed=int(seed),start=int(start),quota=K,branch=branch,
              unique=len(unique),pairs_per_pass=M,retained=len(X),block=int(block),seconds=time.monotonic()-t),indent=1)+'\n')
if __name__=='__main__':generate(*sys.argv[1:])

